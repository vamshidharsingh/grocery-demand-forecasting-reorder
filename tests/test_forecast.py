"""Tests for the feature table, the forecasters and the backtest.

The one that matters most is `test_features_cannot_see_past_their_origin`. Leakage is
the failure mode that makes a forecasting project look excellent and be worthless,
and it never announces itself: the metrics simply come out too good. So rather than
reading the feature code and believing it, the test rewrites every value after the
origin and asserts not one feature moved.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from fresh import backtest, features, metrics, reconcile
from fresh.config import DataConfig
from fresh.forecast import Conformal, QuantileGbm, moving_average, seasonal_naive
from fresh.metrics import QUANTILES, quantile_column


def _panel(config: DataConfig) -> pl.DataFrame:
    return features.panel(config=config)


def _origin(panel: pl.DataFrame, days_before_end: int = 7) -> date:
    last = panel.filter(pl.col("split") == "train")["date"].max()
    assert isinstance(last, date)
    return last - timedelta(days=days_before_end)


# -- features -----------------------------------------------------------------


def test_features_cannot_see_past_their_origin(forecast_config: DataConfig) -> None:
    """Rewriting the future must not move a single feature."""
    panel = _panel(forecast_config)
    origin = _origin(panel, 14)
    classes = features.demand_classes("train", forecast_config)

    honest = features.at_origin(panel, origin, classes=classes)
    tampered_panel = panel.with_columns(
        pl.when(pl.col("date") > origin)
        .then(pl.col("demand_recovered") * 1000.0 + 7.0)
        .otherwise(pl.col("demand_recovered"))
        .alias("demand_recovered")
    )
    tampered = features.at_origin(tampered_panel, origin, classes=classes)

    names = features.feature_names(honest)
    assert names
    order = ["series_id", "horizon"]
    left = honest.sort(order).select(names)
    right = tampered.sort(order).select(names)
    assert left.equals(right), "a feature changed when only the future changed"
    # The target must move, or the tampering missed and the test proves nothing.
    assert not honest.sort(order)["y_true"].equals(tampered.sort(order)["y_true"])


def test_targets_sit_the_horizon_after_the_origin(forecast_config: DataConfig) -> None:
    panel = _panel(forecast_config)
    origin = _origin(panel, 14)
    rows = features.at_origin(
        panel, origin, classes=features.demand_classes("train", forecast_config)
    )

    offsets = (rows["date"] - rows["origin"]).dt.total_days()
    assert sorted(set(offsets.to_list())) == list(features.HORIZONS)
    assert (offsets == rows["horizon"]).all()


def test_origins_are_spaced_and_have_history() -> None:
    grid = features.origin_grid(date(2024, 3, 28), date(2024, 6, 18), step_days=7)
    assert grid == sorted(grid)
    assert max(grid) == date(2024, 6, 18)
    assert min(grid) >= date(2024, 3, 28) + timedelta(days=features.HISTORY_DAYS - 1)
    assert all((b - a).days == 7 for a, b in zip(grid, grid[1:], strict=False))
    assert (
        features.origin_grid(date(2024, 3, 28), date(2024, 6, 18), 7, most_recent=2) == grid[-2:]
    )


# -- baselines ----------------------------------------------------------------


def test_seasonal_naive_reads_the_same_weekday_a_week_earlier(
    forecast_config: DataConfig,
) -> None:
    """Built on a panel where demand encodes its own date, so the answer is known."""
    panel = _panel(forecast_config).with_columns(
        (pl.col("date").dt.ordinal_day() * 1.0).alias("demand_recovered")
    )
    origin = _origin(panel, 14)
    rows = features.at_origin(panel, origin)
    forecast = seasonal_naive(rows)

    joined = forecast.join(
        rows.select("series_id", "horizon", "date"), on=["series_id", "horizon"]
    )
    expected = (joined["date"] - timedelta(days=7)).dt.ordinal_day().cast(pl.Float64)
    assert np.allclose(joined[quantile_column(0.5)].to_numpy(), expected.to_numpy())


@pytest.mark.parametrize("model", [seasonal_naive, moving_average])
def test_baseline_quantiles_are_ordered_and_non_negative(
    model: object, forecast_config: DataConfig
) -> None:
    panel = _panel(forecast_config)
    rows = features.at_origin(panel, _origin(panel, 14))
    forecast = model(rows)  # type: ignore[operator]

    values = forecast.select([quantile_column(q) for q in QUANTILES]).to_numpy()
    assert (values >= 0).all()
    assert (np.diff(values, axis=1) >= -1e-9).all()


# -- the global model ---------------------------------------------------------


def test_the_gbm_learns_and_orders_its_quantiles(forecast_config: DataConfig) -> None:
    panel = _panel(forecast_config)
    classes = features.demand_classes("train", forecast_config)
    origins = features.origin_grid(
        panel["date"].min(), _origin(panel, 14), step_days=7, most_recent=3
    )
    train = features.build(panel, origins, "demand_recovered", classes)
    model = QuantileGbm().fit(train, features.feature_names(train))

    scored = features.at_origin(panel, _origin(panel, 7), classes=classes)
    forecast = model.predict(scored)
    values = forecast.select([quantile_column(q) for q in QUANTILES]).to_numpy()
    assert (values >= 0).all()
    assert (np.diff(values, axis=1) >= -1e-9).all()
    assert not model.importance().is_empty()


def test_predict_before_fit_is_an_error(forecast_config: DataConfig) -> None:
    panel = _panel(forecast_config)
    with pytest.raises(RuntimeError, match="call fit before predict"):
        QuantileGbm().predict(features.at_origin(panel, _origin(panel, 14)))


# -- conformal ----------------------------------------------------------------


def test_conformal_pulls_a_biased_quantile_back_towards_its_nominal_level() -> None:
    """A model whose 90th percentile only holds half the outcomes must be corrected."""
    rng = np.random.default_rng(7)
    truth = rng.normal(10.0, 2.0, 4000)
    columns = {quantile_column(q): np.full(4000, 10.0) for q in QUANTILES}
    frame = pl.DataFrame({"y_true": truth, "horizon": np.ones(4000, dtype=np.int32), **columns})

    before = float((frame["y_true"] <= frame[quantile_column(0.9)]).mean())
    calibrated = Conformal().fit(frame).apply(frame)
    after = float((calibrated["y_true"] <= calibrated[quantile_column(0.9)]).mean())

    assert before == pytest.approx(0.5, abs=0.05)
    assert after == pytest.approx(0.9, abs=0.03)


# -- metrics ------------------------------------------------------------------


def test_metrics_match_a_hand_computed_example() -> None:
    frame = pl.DataFrame(
        {
            "series_id": [1, 1, 1, 1],
            "y_true": [10.0, 20.0, 30.0, 40.0],
            "mase_scale": [5.0, 5.0, 5.0, 5.0],
            "horizon": [1, 2, 3, 4],
            **{quantile_column(q): [8.0, 18.0, 33.0, 44.0] for q in QUANTILES},
        }
    )
    scored = metrics.score(frame)

    # Errors are -2, -2, +3, +4: absolute sum 11, signed sum 3, demand sum 100.
    assert scored["wape"][0] == pytest.approx(0.11)
    assert scored["bias"][0] == pytest.approx(0.03)
    assert scored["mase"][0] == pytest.approx(11 / 4 / 5)


def test_mase_scale_only_sees_days_up_to_the_origin(forecast_config: DataConfig) -> None:
    panel = _panel(forecast_config)
    origin = _origin(panel, 14)
    scale = metrics.seasonal_naive_scale(panel, "demand_recovered", origin)
    tampered = metrics.seasonal_naive_scale(
        panel.with_columns(
            pl.when(pl.col("date") > origin)
            .then(pl.lit(999.0))
            .otherwise(pl.col("demand_recovered"))
            .alias("demand_recovered")
        ),
        "demand_recovered",
        origin,
    )
    assert scale.sort("series_id").equals(tampered.sort("series_id"))


# -- folds and the backtest ---------------------------------------------------


def test_folds_never_overlap_and_never_look_forward(forecast_config: DataConfig) -> None:
    panel = _panel(forecast_config)
    built = backtest.folds(panel, count=3, config=forecast_config)

    assert len(built) == 3
    windows = [(f.first_scored_day, f.last_scored_day) for f in built]
    assert windows == sorted(windows)
    for earlier, later in zip(windows, windows[1:], strict=False):
        assert earlier[1] < later[0], "two folds score the same day"
    for fold in built:
        # Training targets end a week before the calibration week, which itself ends
        # on the origin. Nothing a fold fits on reaches the week it is scored on.
        assert max(fold.fit_origins) + timedelta(days=7) <= min(fold.calibration_origins)
        assert max(fold.calibration_origins) + timedelta(days=7) <= fold.origin
        assert fold.origin < fold.first_scored_day


def test_no_fold_reaches_into_the_evaluation_split(forecast_config: DataConfig) -> None:
    """The backtest lives inside the training split. The eval week is touched once.

    An off-by-one here is invisible in the metrics and quietly spends the held-out
    week, so it is asserted rather than trusted.
    """
    panel = _panel(forecast_config)
    last_train_day = panel.filter(pl.col("split") == "train")["date"].max()
    for fold in backtest.folds(panel, count=3, config=forecast_config):
        assert fold.last_scored_day <= last_train_day
        assert max(fold.fit_origins) <= last_train_day


def test_the_final_run_forecasts_exactly_the_evaluation_week(
    forecast_config: DataConfig,
) -> None:
    panel = _panel(forecast_config)
    evaluation = panel.filter(pl.col("split") == "eval")
    last_train_day = panel.filter(pl.col("split") == "train")["date"].max()
    fold = backtest._fold("eval", last_train_day, panel["date"].min())

    assert fold.first_scored_day == evaluation["date"].min()
    assert max(fold.fit_origins) <= last_train_day
    assert max(fold.calibration_origins) <= last_train_day


def test_the_backtest_scores_every_model_on_both_subsets(forecast_config: DataConfig) -> None:
    results = backtest.run(config=forecast_config, count=1, with_slow_models=False)

    overall = results["in_stock_days_overall"]
    assert set(overall["model"]) == {*backtest.BASELINE_MODELS, *backtest.GLOBAL_MODELS}
    for column in ("wape", "bias", "mase", "coverage_80", "pinball_mean"):
        assert overall[column].null_count() == 0
    assert (overall["wape"] >= 0).all()
    assert "in_stock_days_by_class" in results
    assert "in_stock_days_by_horizon" in results


def test_the_ablation_fits_both_arms_on_their_own_target(forecast_config: DataConfig) -> None:
    """Both arms must be scored against recovered demand, whatever they trained on."""
    panel = _panel(forecast_config)
    classes = features.demand_classes("train", forecast_config)
    fold = backtest.folds(panel, count=1, config=forecast_config)[0]
    predictions = backtest.run_fold(panel, classes, fold, forecast_config, with_slow_models=False)

    assert {"lgbm_raw", "lgbm_recovered"} <= set(predictions)
    for table in predictions.values():
        assert (table["y_true"] == table["demand_recovered"]).all()


def test_predictions_are_written_for_the_simulator(forecast_config: DataConfig) -> None:
    panel = _panel(forecast_config)
    classes = features.demand_classes("train", forecast_config)
    fold = backtest.folds(panel, count=1, config=forecast_config)[0]
    predictions = backtest.run_fold(panel, classes, fold, forecast_config, with_slow_models=False)
    out = backtest.save_predictions(predictions, fold.name, forecast_config)

    written = {path.stem for path in out.glob("*.parquet")}
    assert written == set(predictions)
    reread = pl.read_parquet(out / "lgbm_recovered.parquet")
    assert quantile_column(0.9) in reread.columns


# -- reconciliation -----------------------------------------------------------


def _reconciliation_case() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Three series in one store-category, plus a loner, on a single day.

    The base forecasts sum to 9.0 and the parent says 12.0, so there are 3.0 to
    share out. Series 1 was three times as wrong as series 2 and 3 on the
    calibration window, so MinT gives it three times the adjustment.
    """
    day = date(2024, 6, 12)
    base = pl.DataFrame(
        {
            "series_id": [1, 2, 3, 4],
            "date": [day] * 4,
            "origin": [day - timedelta(days=1)] * 4,
            "horizon": [1] * 4,
            "y_true": [4.0, 3.0, 3.0, 5.0],
            reconcile.POINT: [3.0, 3.0, 3.0, 5.0],
        }
    )
    links = pl.DataFrame(
        {
            "series_id": [1, 2, 3, 4],
            "store_id": [10, 10, 10, 10],
            "first_category_id": [1, 1, 1, 2],
            "parent_series_id": [0, 0, 0, 1],
        }
    )
    # The real forecast frame carries the series' own category columns, which are
    # also the group keys. They must not collide with the membership join.
    parent = pl.DataFrame(
        {
            "series_id": [0, 1],
            "date": [day, day],
            "store_id": [10, 10],
            "first_category_id": [1, 2],
            reconcile.POINT: [12.0, 99.0],
        }
    )
    calibration = pl.DataFrame(
        {
            "series_id": [1, 2, 3, 4],
            reconcile.POINT: [0.0, 0.0, 0.0, 0.0],
            "y_true": [3.0, 1.0, 1.0, 1.0],
        }
    )
    return base, parent, links, calibration


def test_reconciliation_makes_the_series_add_up_to_their_parent() -> None:
    base, parent, links, calibration = _reconciliation_case()
    out = reconcile.Reconciler().fit(calibration).apply(base, parent, links)

    group = out.filter(pl.col("series_id").is_in([1, 2, 3]))
    assert float(group[reconcile.POINT].sum()) == pytest.approx(12.0)
    assert reconcile.coherence(out, parent, links) == pytest.approx(0.0, abs=1e-9)


def test_reconciliation_moves_the_series_it_forecasts_worst() -> None:
    base, parent, links, calibration = _reconciliation_case()
    out = reconcile.Reconciler().fit(calibration).apply(base, parent, links).sort("series_id")

    # Weights are 9, 1, 1, so the 3.0 discrepancy splits 2.45 / 0.27 / 0.27.
    values = out[reconcile.POINT].to_list()
    assert values[0] == pytest.approx(3.0 + 3.0 * 9 / 11)
    assert values[1] == pytest.approx(3.0 + 3.0 * 1 / 11)
    assert values[2] == pytest.approx(values[1])


def test_a_series_that_is_its_own_group_is_left_alone() -> None:
    base, parent, links, calibration = _reconciliation_case()
    out = reconcile.Reconciler().fit(calibration).apply(base, parent, links).sort("series_id")
    assert float(out[reconcile.POINT][3]) == pytest.approx(5.0)


def test_reconciliation_never_returns_a_negative_forecast() -> None:
    base, parent, links, calibration = _reconciliation_case()
    out = (
        reconcile.Reconciler()
        .fit(calibration)
        .apply(base, parent.with_columns(pl.lit(0.0).alias(reconcile.POINT)), links)
    )
    assert (out[reconcile.POINT] >= 0).all()


def test_reconciling_before_fitting_is_an_error() -> None:
    base, parent, links, _ = _reconciliation_case()
    with pytest.raises(RuntimeError, match="call fit before apply"):
        reconcile.Reconciler().apply(base, parent, links)


def test_the_parent_panel_is_the_sum_of_its_children(forecast_config: DataConfig) -> None:
    panel = _panel(forecast_config)
    parents = reconcile.parent_panel(panel)

    expected = panel.group_by(["store_id", "first_category_id", "date"]).agg(
        pl.col("demand_recovered").sum().alias("expected")
    )
    joined = parents.join(expected, on=["store_id", "first_category_id", "date"], how="inner")
    assert joined.height == parents.height
    assert np.allclose(joined["demand_recovered"].to_numpy(), joined["expected"].to_numpy())
    assert (
        parents["series_id"].n_unique()
        == parents.select("store_id", "first_category_id").unique().height
    )
