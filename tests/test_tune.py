"""Tests for the tuning layers.

Tuning is the phase that changes what the project recommends, so the risks here are
not crashes. They are a pooled number that quietly averages rates it should be
adding, a search that reports the edge of its own range as an optimum, and a
"tuned" result that was fitted on the week it is quoted on. Each of those has a test
below, and the MLflow record has one too, because the brief asks for the dead ends
and a record nobody checked is not a record.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from fresh.config import (
    CostConfig,
    PerishabilityProfile,
    SupplyConfig,
    SupplyDefaults,
)
from fresh.metrics import QUANTILES, quantile_column
from fresh.reorder import Plan
from fresh.simulate import (
    LAST_WEEK,
    MEAN_PLUS_SAFETY,
    NEWSVENDOR_RAW,
    NEWSVENDOR_RECOVERED,
    Outcome,
    Policy,
    Stream,
)
from fresh.tune import (
    LAYER_SERVICE,
    SEARCH_SPACE,
    Objective,
    best_trusted,
    is_trusted,
    log_trial,
    make_study,
    pinball,
    pool,
    run_study,
    service_level_study,
    tracking,
    trial_rows,
)
from fresh.tune_report import ladder, recommended, tune_service_level

START = date(2024, 6, 5)
# Rising across the quantile grid, so a policy's service-level dial actually moves
# the quantity ordered rather than reading the same number five times.
GRID = [0.3, 0.9, 1.4, 1.7, 1.9]


@pytest.fixture
def costs() -> CostConfig:
    return CostConfig(understock=1.0, overstock=0.05, waste=0.35)


@pytest.fixture
def supply(costs: CostConfig) -> SupplyConfig:
    return SupplyConfig(
        perishability_profiles={
            "fresh": PerishabilityProfile(shelf_life_days=3, lead_time_days=1)
        },
        defaults=SupplyDefaults(
            profile="fresh",
            case_pack=0.1,
            min_order_qty=0.0,
            max_order_demand_multiple=5.0,
            review_period_days=1,
        ),
        costs=costs,
    )


def _stream(series: int = 4, days: int = 5, seed: int = 11) -> Stream:
    """A small demand stream with a forecast whose quantiles spread."""
    rng = np.random.default_rng(seed)
    index = list(range(series))
    dates = [START + timedelta(days=offset) for offset in range(days)]
    rows = [
        {
            "series_id": series_id,
            "origin": START - timedelta(days=1),
            "date": START + timedelta(days=horizon - 1),
            "horizon": horizon,
            **{quantile_column(q): value for q, value in zip(QUANTILES, GRID, strict=True)},
        }
        for series_id in index
        for horizon in range(1, 8)
    ]
    forecast = pl.DataFrame(rows)
    history = pl.DataFrame(
        [
            {
                "series_id": series_id,
                "date": START + timedelta(days=offset),
                "sale_recorded": 1.0,
            }
            for series_id in index
            for offset in range(-7, days)
        ]
    )
    return Stream(
        index=index,
        dates=dates,
        demand=rng.gamma(shape=2.0, scale=0.6, size=(series, days)),
        mean_daily_demand=np.full(series, 1.2),
        history=history,
        forecasts={"lgbm_raw_conformal": forecast, "lgbm_recovered_conformal": forecast},
    )


@pytest.fixture
def objective(supply: SupplyConfig) -> Objective:
    """Two folds, so pooling and the fold spread both have something to do."""
    plan = Plan(shelf_life_days=3, lead_time_days=1, case_pack=0.1)
    return Objective(
        streams={"fold_1": _stream(seed=11), "fold_2": _stream(seed=29)},
        plan=plan,
        supply=supply,
    )


def _outcome(policy: str, demand: float, lost: float, wasted: float) -> Outcome:
    return Outcome(
        policy=policy,
        setting=0.5,
        days=5,
        series=1,
        demand=demand,
        sold=demand - lost,
        lost=lost,
        received=demand,
        wasted=wasted,
        stock_days=0.0,
        ordered_days=demand,
    )


# --------------------------------------------------------------------------------
# Pooling folds
# --------------------------------------------------------------------------------


def test_folds_are_pooled_on_the_sums_not_by_averaging_their_rates(
    costs: CostConfig,
) -> None:
    """A quiet fold and a busy one do not get an equal vote.

    The three folds carry different amounts of demand. Averaging each fold's cost per
    unit would weight a week that sold a tenth as much the same as the week beside
    it, which is the mistake the backtest's own pooling rule exists to avoid.
    """
    outcomes = {
        "fold_1": _outcome(NEWSVENDOR_RAW, demand=10.0, lost=1.0, wasted=0.0),
        "fold_2": _outcome(NEWSVENDOR_RAW, demand=1000.0, lost=10.0, wasted=0.0),
    }
    score = pool(outcomes, costs)

    expected = (1.0 + 10.0) / (10.0 + 1000.0)
    assert score.cost_per_unit_demand == pytest.approx(expected)
    averaged = (0.1 + 0.01) / 2
    assert score.cost_per_unit_demand != pytest.approx(averaged)
    assert score.fill_rate == pytest.approx((9.0 + 990.0) / 1010.0)


def test_the_fold_spread_reports_how_far_the_folds_disagreed(costs: CostConfig) -> None:
    """A setting that moves more between folds than between settings is not measured."""
    outcomes = {
        "fold_1": _outcome(NEWSVENDOR_RAW, demand=100.0, lost=2.0, wasted=0.0),
        "fold_2": _outcome(NEWSVENDOR_RAW, demand=100.0, lost=8.0, wasted=0.0),
    }
    score = pool(outcomes, costs)
    assert score.per_fold == pytest.approx({"fold_1": 0.02, "fold_2": 0.08})
    assert score.spread == pytest.approx((0.08 - 0.02) / 0.05)


def test_a_single_fold_has_no_spread(costs: CostConfig) -> None:
    score = pool({"fold_1": _outcome(NEWSVENDOR_RAW, 100.0, 2.0, 0.0)}, costs)
    assert score.spread == 0.0


def test_pooling_nothing_is_an_error(costs: CostConfig) -> None:
    with pytest.raises(ValueError, match="no demand"):
        pool({"fold_1": _outcome(NEWSVENDOR_RAW, 0.0, 0.0, 0.0)}, costs)


# --------------------------------------------------------------------------------
# The trusted-quantile floor
# --------------------------------------------------------------------------------


def _study_with(values: dict[float, float], policy: str) -> object:
    """A finished study whose trials ran at known settings for known costs."""
    dial, low, high = SEARCH_SPACE[policy]
    study = make_study(f"{LAYER_SERVICE}-{policy}-fixture", seed=3)
    queued = list(values)

    def run(trial: object) -> float:
        setting = trial.suggest_float(dial, low, high)  # type: ignore[attr-defined]
        closest = min(queued, key=lambda point: abs(point - setting))
        trial.set_user_attr("trusted", is_trusted(policy, setting))  # type: ignore[attr-defined]
        return values[closest]

    return run_study(study, run, trials=len(queued), enqueue=[{dial: point} for point in queued])


def test_the_cheapest_setting_below_the_floor_is_reported_but_not_chosen() -> None:
    """Phase 5's finding was that the optimum sits in the uncalibrated part of the grid.

    The search is allowed down there on purpose — stopping it at the floor would
    report the floor as the optimum and hide the fact — so something afterwards has
    to separate "cheapest" from "cheapest we are willing to stand behind".
    """
    study = _study_with({0.30: 0.084, 0.55: 0.090, 0.80: 0.102}, NEWSVENDOR_RECOVERED)
    assert study.best_trial.params["service_level"] == pytest.approx(0.30)

    trusted = best_trusted(study)
    assert trusted is not None
    assert trusted.params["service_level"] == pytest.approx(0.55)
    assert trusted.value == pytest.approx(0.090)


def test_a_policy_that_reads_no_quantile_is_always_trusted() -> None:
    """The floor is a statement about the fitted quantile grid, not about low orders.

    The average-plus-safety policy sums the median column and adds a cushion; a
    negative cushion is unusual but it never reads between two fitted percentiles, so
    the calibration finding simply does not apply to it.
    """
    study = _study_with({-0.7: 0.084, 0.0: 0.089, 1.0: 0.120}, MEAN_PLUS_SAFETY)
    trusted = best_trusted(study)
    assert trusted is not None
    assert trusted.params["safety_days"] == pytest.approx(-0.7)


# --------------------------------------------------------------------------------
# Running a study
# --------------------------------------------------------------------------------


def test_a_study_finds_a_setting_at_least_as_good_as_the_one_it_started_from(
    objective: Objective,
) -> None:
    policy = Policy(MEAN_PLUS_SAFETY, model="lgbm_recovered_conformal")
    shipped = objective.score(policy)
    study = service_level_study(objective, policy, trials=12)

    assert study.best_value <= shipped.cost_per_unit_demand + 1e-12
    assert len(study.trials) == 12


def test_every_trial_is_kept_with_what_it_cost(objective: Objective) -> None:
    """The dead ends are the deliverable, so the losing trials have to survive."""
    policy = Policy(NEWSVENDOR_RECOVERED, model="lgbm_recovered_conformal")
    study = service_level_study(objective, policy, trials=10)
    rows = trial_rows(study, LAYER_SERVICE)

    assert rows.height == 10
    assert rows["cost_per_unit_demand"].null_count() == 0
    assert {"param_service_level", "fill_rate", "waste_rate", "trusted"} <= set(rows.columns)
    assert rows["cost_fold_1"].null_count() == 0


def test_the_supply_study_reuses_the_levels_it_was_given(objective: Objective) -> None:
    """The case pack is applied to the gap between the level and the position, not to
    the level, so the expensive half of the work is done once."""
    policy = Policy(NEWSVENDOR_RECOVERED, model="lgbm_recovered_conformal", service_level=0.6)
    cached = objective.targets(policy)
    from dataclasses import replace

    tight = objective.score_targets(policy, cached, replace(objective.plan, case_pack=0.1))
    loose = objective.score_targets(policy, cached, replace(objective.plan, case_pack=2.0))
    assert tight.cost_per_unit_demand != loose.cost_per_unit_demand


# --------------------------------------------------------------------------------
# What gets recommended
# --------------------------------------------------------------------------------


def test_the_rule_of_thumb_is_never_recommended() -> None:
    """It is the thing being competed against, not a candidate, even if it wins."""
    chosen = {
        LAST_WEEK: {"cost_per_unit_demand": 0.01},
        MEAN_PLUS_SAFETY: {"cost_per_unit_demand": 0.09},
        NEWSVENDOR_RAW: {"cost_per_unit_demand": 0.10},
        NEWSVENDOR_RECOVERED: {"cost_per_unit_demand": 0.11},
    }
    assert recommended(chosen) == MEAN_PLUS_SAFETY


def test_the_ladder_reports_each_layer_against_the_one_above_it(
    objective: Objective,
) -> None:
    result = tune_service_level(objective, trials=6)
    rows = ladder(result, None, None, recommended(result.chosen))

    assert rows["step"].to_list() == [0, 1]
    shipped, tuned = rows.row(0, named=True), rows.row(1, named=True)
    assert shipped["change"] == 0.0
    # The tuned row can only be cheaper, because the study it came from started from
    # the shipped setting and minimises.
    assert tuned["cost_per_unit_demand"] <= shipped["cost_per_unit_demand"] + 1e-12
    assert tuned["change"] <= 0.0


# --------------------------------------------------------------------------------
# Pinball loss
# --------------------------------------------------------------------------------


def test_pinball_matches_a_hand_computed_example() -> None:
    """One row, one quantile, both sides of the forecast."""
    frame = pl.DataFrame(
        {
            "y_true": [2.0, 0.0],
            "oos_hours_window": [0, 0],
            **{quantile_column(q): [1.0, 1.0] for q in QUANTILES},
        }
    )
    # Under-forecast by 1 costs q; over-forecast by 1 costs 1 - q. Averaged over the
    # two rows that is (q + (1 - q)) / 2 = 0.5 for every quantile, so the mean is 0.5.
    assert pinball(frame) == pytest.approx(0.5)


def test_pinball_ignores_days_whose_truth_is_itself_a_recovery_estimate() -> None:
    """A censored day's truth came out of Phase 2, not off a till, which is why the
    Phase 3 headline is reported on in-stock days and this is scored the same way."""
    frame = pl.DataFrame(
        {
            "y_true": [2.0, 100.0],
            "oos_hours_window": [0, 9],
            **{quantile_column(q): [2.0, 1.0] for q in QUANTILES},
        }
    )
    assert pinball(frame) == pytest.approx(0.0)


# --------------------------------------------------------------------------------
# The MLflow record
# --------------------------------------------------------------------------------


def test_every_trial_lands_in_mlflow_under_its_layer(tmp_path: Path) -> None:
    """The brief asks for every run to be tracked, so the tracking is tested."""
    import mlflow

    database = tmp_path / "mlflow.db"
    with tracking("service_level", database=database, artifacts=tmp_path / "mlruns"):
        log_trial("service_level", {"service_level": 0.6}, {"cost_per_unit_demand": 0.09})
        log_trial("service_level", {"service_level": 0.9}, {"cost_per_unit_demand": 0.11})

    mlflow.set_tracking_uri(f"sqlite:///{database.resolve()}")
    experiment = mlflow.get_experiment_by_name("fresh-demand-tuning")
    assert experiment is not None
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
    costs = sorted(runs["metrics.cost_per_unit_demand"].dropna().tolist())
    assert costs == pytest.approx([0.09, 0.11])
    assert (runs["tags.layer"] == "service_level").any()


def test_a_trial_with_an_unloggable_metric_does_not_stop_the_study(tmp_path: Path) -> None:
    """A fold with no demand gives a NaN. Losing the record is better than losing the run."""
    import mlflow

    database = tmp_path / "mlflow.db"
    with tracking("model", database=database, artifacts=tmp_path / "mlruns"):
        log_trial("model", {"num_leaves": 63}, {"pinball_mean": float("nan")})

    mlflow.set_tracking_uri(f"sqlite:///{database.resolve()}")
    experiment = mlflow.get_experiment_by_name("fresh-demand-tuning")
    assert experiment is not None
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
    assert runs.height if hasattr(runs, "height") else len(runs) >= 1


# --------------------------------------------------------------------------------
# The discipline
# --------------------------------------------------------------------------------


def test_confirming_before_tuning_is_refused(tmp_path: Path) -> None:
    """The evaluation week is read after the settings are fixed, not instead of them.

    Confirming reads the settings off disk rather than taking them as arguments, so
    there is no way to quote an evaluation number for a setting that was never
    written down as a decision.
    """
    from fresh.config import DataConfig, PathsConfig, SourceConfig
    from fresh.tune_report import confirm

    config = DataConfig(
        source=SourceConfig(
            hf_repo="fixture/none",
            revision="main",
            license="CC BY 4.0",
            citation="fixture",
            files={"train": "train.parquet", "eval": "eval.parquet"},
        ),
        checksums={},
        paths=PathsConfig(raw=tmp_path, parquet=tmp_path, reports=tmp_path / "reports"),
        series_key=["store_id", "product_id"],
        trading_hours=(6, 22),
    )
    (tmp_path / "reports" / "tables").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="Run `fresh tune` first"):
        confirm(config=config)


# --------------------------------------------------------------------------------
# The figure titles
# --------------------------------------------------------------------------------


def _ladder_frame(steps: list[tuple[str, float]]) -> pl.DataFrame:
    first = steps[0][1]
    return pl.DataFrame(
        [
            {
                "step": index,
                "layer": layer,
                "label": layer,
                "cost_per_unit_demand": cost,
                "change": 0.0 if index == 0 else (cost - steps[index - 1][1]) / first,
            }
            for index, (layer, cost) in enumerate(steps)
        ]
    )


def test_the_ladder_title_names_the_layer_the_money_was_actually_in() -> None:
    """A title asserting that the model bought nothing would be the easiest number in
    the project to leave behind when the next run says otherwise, so it is computed."""
    from fresh.tune_report import _ladder_title

    title = _ladder_title(
        _ladder_frame(
            [("shipped", 0.1600), ("service_level", 0.0900), ("supply", 0.0880), ("model", 0.0880)]
        )
    )
    assert "45%" in title
    assert "service level" in title
    assert "the model hyperparameters buy nothing" in title


def test_the_ladder_title_says_so_when_tuning_found_nothing() -> None:
    from fresh.tune_report import _ladder_title

    title = _ladder_title(_ladder_frame([("shipped", 0.09), ("service_level", 0.09)]))
    assert title == "Tuning the dials did not make the shipped policy cheaper"
