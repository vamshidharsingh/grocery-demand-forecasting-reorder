"""Fitting the dials to simulated cost, in the order that the money is in.

Phases 3 and 4 chose their settings from a formula and a default. Phase 5 priced
them and found that the formula is wrong for this problem: every policy is cheapest
well below the quantile the newsvendor critical ratio picks, because the ratio
treats each order as a single period where surplus is written off, while a
three-day shelf re-ordered daily carries most surplus into tomorrow. So the thing
being tuned here is an ordering decision, and the objective is what the decision
costs, not how accurate the forecast behind it was.

**Three layers, in descending order of what they are worth.** The service level
needs no retraining and one simulator run per trial. The supply assumptions that
are really choices — the case pack above all — need no retraining either. The
LightGBM hyperparameters need five quantile models fitted per trial per fold, which
on this machine is about three minutes a fold, and Phase 3 already measured that
nearly two thirds of the model's gain comes from two rolling means. A layer that
buys nothing is reported as buying nothing rather than quietly dropped.

**Everything is tuned on the three rolling-origin folds and reported once on the
evaluation week.** Tuning on `eval` and then quoting `eval` would be the same
mistake the rest of the project is careful not to make. `fresh tune --confirm`
reads the evaluation week after the settings are fixed, and nothing re-tunes on
what it finds.

Optuna is close to overkill for a one-dimensional sweep, and the first layer is
one. It is used anyway because the study is also where the dead ends are recorded:
every trial of every layer lands in the same MLflow store and the same trial table,
so "what was tried and what did not work" is a query rather than a memory.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from fresh import logs
from fresh.config import (
    REPO_ROOT,
    CostConfig,
    DataConfig,
    SupplyConfig,
    data_config,
    supply_config,
)
from fresh.metrics import QUANTILES, quantile_column
from fresh.reorder import Plan, plan_for
from fresh.simulate import (
    DEFAULT_POLICIES,
    LAST_WEEK,
    MEAN_PLUS_SAFETY,
    NEWSVENDOR_RAW,
    NEWSVENDOR_RECOVERED,
    TRUSTED_QUANTILE_FLOOR,
    Floats,
    Outcome,
    Policy,
    Stream,
    run_with_targets,
    targets_for,
)
from fresh.simulate_report import build_stream

if TYPE_CHECKING:
    import optuna

log = logs.get("tune")

# The rolling-origin folds Phase 3 wrote to disk. Tuning sees these and nothing else.
TUNING_FOLDS: tuple[str, ...] = ("fold_1", "fold_2", "fold_3")
EVAL_SET = "eval"

LAYER_SERVICE = "service_level"
LAYER_SUPPLY = "supply"
LAYER_MODEL = "model"
LAYERS: tuple[str, ...] = (LAYER_SERVICE, LAYER_SUPPLY, LAYER_MODEL)

# Trial budgets. The first two layers cost a fraction of a second a trial and could
# afford hundreds; the third fits five quantile models per fold per trial, which is
# about three minutes a fold on a 16 GB Intel laptop, so eight trials is an hour.
# ADR 0010 states the budget rather than leaving it to be inferred from a log.
TRIALS: dict[str, int] = {LAYER_SERVICE: 60, LAYER_SUPPLY: 40, LAYER_MODEL: 8}

# Where MLflow writes. The brief allowed a local file store; MLflow 3.18 refuses one
# outright ("in maintenance mode") unless MLFLOW_ALLOW_FILE_STORE is set, so the
# runs go into a local SQLite file instead. It is still a file on this machine with
# no server to start, which is what the brief was asking for. Artifacts go beside it
# under `mlruns/`. Both are in `.gitignore`: these are run records, not results.
TRACKING_DB = REPO_ROOT / "mlflow.db"
ARTIFACTS = REPO_ROOT / "mlruns"
EXPERIMENT = "fresh-demand-tuning"

# The dial each policy is tuned on, and the range it is searched over. The newsvendor
# ranges reach below TRUSTED_QUANTILE_FLOOR on purpose: Phase 5 found the optimum
# down there, and a search stopped at the floor would report the floor as the answer
# and hide the fact. Which side of the floor the optimum landed is reported instead.
SEARCH_SPACE: dict[str, tuple[str, float, float]] = {
    LAST_WEEK: ("multiplier", 0.4, 2.5),
    MEAN_PLUS_SAFETY: ("safety_days", -1.0, 3.0),
    NEWSVENDOR_RAW: ("service_level", 0.15, 0.95),
    NEWSVENDOR_RECOVERED: ("service_level", 0.15, 0.95),
}


# --------------------------------------------------------------------------------
# What a setting is worth
# --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Score:
    """One setting's cost over the folds it was scored on.

    Pooled on the underlying sums rather than by averaging each fold's rate: a fold's
    cost is cost over demand, and the three folds carry different amounts of demand,
    so averaging the ratios would weight a quiet week like a busy one. The same rule
    the backtest pools folds under.
    """

    cost_per_unit_demand: float
    fill_rate: float
    waste_rate: float
    per_fold: dict[str, float]

    @property
    def spread(self) -> float:
        """Widest gap between any two folds, as a share of the pooled cost.

        A setting whose cost moves more between folds than two settings differ by is
        not a setting that has been measured, and the figures say so.
        """
        values = list(self.per_fold.values())
        if len(values) < 2 or not self.cost_per_unit_demand:
            return 0.0
        return (max(values) - min(values)) / self.cost_per_unit_demand


def pool(outcomes: dict[str, Outcome], costs: CostConfig) -> Score:
    """Add up several folds' outcomes into one number per quantity."""
    demand = sum(outcome.demand for outcome in outcomes.values())
    received = sum(outcome.received for outcome in outcomes.values())
    if not demand:
        raise ValueError("no demand in any fold: nothing to score")
    return Score(
        cost_per_unit_demand=sum(outcome.cost(costs) for outcome in outcomes.values()) / demand,
        fill_rate=sum(outcome.sold for outcome in outcomes.values()) / demand,
        waste_rate=(sum(outcome.wasted for outcome in outcomes.values()) / received)
        if received
        else 0.0,
        per_fold={name: outcome.cost_per_unit_demand(costs) for name, outcome in outcomes.items()},
    )


@dataclass
class Objective:
    """The simulated cost of a policy over a fixed set of forecast sets.

    Holds one `Stream` per fold, built once. Building a stream reads the recovered
    parquet and a forecast parquet, which is most of a second; a study of sixty
    trials would otherwise spend a minute reading the same files back.
    """

    streams: dict[str, Stream]
    plan: Plan
    supply: SupplyConfig

    @property
    def costs(self) -> CostConfig:
        return self.supply.costs

    def outcomes(self, policy: Policy, plan: Plan | None = None) -> dict[str, Outcome]:
        """Run one policy over every fold, unpooled.

        Returned per fold rather than summed because a caller tuning the model needs
        to pool its own folds against a different forecast table, and pooling twice
        would average rates that have to be added.
        """
        plan = plan or self.plan
        built = {}
        for name, stream in self.streams.items():
            seed, targets = targets_for(policy, stream, plan, self.costs)
            built[name] = run_with_targets(policy, stream, plan, seed, targets)
        return built

    def score(self, policy: Policy, plan: Plan | None = None) -> Score:
        """Run one policy over every fold and pool the result."""
        return pool(self.outcomes(policy, plan), self.costs)

    def targets(self, policy: Policy) -> dict[str, tuple[Floats, Floats]]:
        """The order-up-to levels for one policy, per fold.

        The levels do not depend on the case pack, the supplier minimum or the order
        cap: those are applied to the gap between the level and the stock position.
        So a study over supply parameters computes them once and re-runs only the
        shelf, which is the cheap half.
        """
        return {
            name: targets_for(policy, stream, self.plan, self.costs)
            for name, stream in self.streams.items()
        }

    def score_targets(
        self,
        policy: Policy,
        cached: dict[str, tuple[Floats, Floats]],
        plan: Plan,
    ) -> Score:
        outcomes = {
            name: run_with_targets(policy, self.streams[name], plan, *cached[name])
            for name in cached
        }
        return pool(outcomes, self.costs)


def build_objective(
    folds: Sequence[str] = TUNING_FOLDS,
    config: DataConfig | None = None,
    supply: SupplyConfig | None = None,
    models: Sequence[str] | None = None,
) -> Objective:
    config = config or data_config()
    supply = supply or supply_config()
    plan = plan_for(None, supply)
    wanted = tuple(
        models
        if models is not None
        else sorted({p.model for p in DEFAULT_POLICIES if p.model is not None})
    )
    streams = {name: build_stream(name, wanted, config, plan) for name in folds}
    log.info("objective built", folds=list(streams), models=list(wanted))
    return Objective(streams=streams, plan=plan, supply=supply)


# --------------------------------------------------------------------------------
# MLflow
# --------------------------------------------------------------------------------


def tracking_uri(database: Path = TRACKING_DB) -> str:
    return f"sqlite:///{database.resolve()}"


@contextmanager
def tracking(
    layer: str,
    database: Path = TRACKING_DB,
    artifacts: Path = ARTIFACTS,
    tags: dict[str, str] | None = None,
) -> Any:
    """One parent MLflow run per layer, with every trial nested under it.

    Every result that matters is also written to `reports/tables` as CSV, so the
    record can be read without MLflow installed and without this database. What
    MLflow adds is the run-by-run history the brief asked to keep.
    """
    import mlflow

    artifacts.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri(database))
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=artifacts.resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"{layer}-study") as parent:
        mlflow.set_tags({"layer": layer, **(tags or {})})
        yield parent


def log_trial(layer: str, params: dict[str, Any], metrics: dict[str, float]) -> None:
    """Record one trial as a nested run. Dead ends are the point of keeping these."""
    import mlflow

    with mlflow.start_run(run_name=f"{layer}-trial", nested=True):
        mlflow.log_params({key: _loggable(value) for key, value in params.items()})
        mlflow.log_metrics({key: value for key, value in metrics.items() if _finite(value)})


def _loggable(value: Any) -> Any:
    return value if isinstance(value, int | float | str | bool) else str(value)


def _finite(value: float) -> bool:
    return isinstance(value, int | float) and math.isfinite(float(value))


# --------------------------------------------------------------------------------
# Studies
# --------------------------------------------------------------------------------


def sampler(seed: int) -> optuna.samplers.BaseSampler:
    import optuna

    # Seeded, because a tuning result nobody can reproduce is not a result. The
    # startup trials are random: TPE needs something to model before it can sample.
    return optuna.samplers.TPESampler(seed=seed, n_startup_trials=10)


def make_study(name: str, seed: int) -> optuna.Study:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.create_study(study_name=name, direction="minimize", sampler=sampler(seed))


def run_study(
    study: optuna.Study,
    objective: Callable[[optuna.Trial], float],
    trials: int,
    enqueue: Iterable[dict[str, Any]] = (),
) -> optuna.Study:
    """Run a study, with the settings already shipped queued first.

    The shipped setting goes in as a trial rather than being compared afterwards, so
    the study's own best value is directly the answer to "did tuning beat what was
    there", and the trial table shows it in the same units as everything else.
    """
    for params in enqueue:
        study.enqueue_trial(params, skip_if_exists=True)
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    return study


def trial_rows(study: optuna.Study, layer: str) -> pl.DataFrame:
    """Every trial of one study, as a table. This is the dead-end record."""
    rows = []
    for trial in study.trials:
        row: dict[str, Any] = {
            "layer": layer,
            "study": study.study_name,
            "trial": trial.number,
            "state": trial.state.name,
            "cost_per_unit_demand": trial.value,
        }
        row.update({f"param_{key}": value for key, value in trial.params.items()})
        row.update(
            {key: value for key, value in trial.user_attrs.items() if not key.startswith("_")}
        )
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


# --------------------------------------------------------------------------------
# Layer 1: the service level
# --------------------------------------------------------------------------------


def service_level_study(
    objective: Objective,
    policy: Policy,
    trials: int = TRIALS[LAYER_SERVICE],
    seed: int = 7,
) -> optuna.Study:
    """Walk one policy's own dial, scored on simulated cost over the folds.

    Each policy's dial means a different thing — a quantile, days of safety stock, a
    multiplier on last week — so each gets its own study. What makes them comparable
    is the objective, which is the same cost over the same folds.
    """
    name, low, high = SEARCH_SPACE[policy.name]
    shipped = _shipped_setting(policy)

    def run(trial: optuna.Trial) -> float:
        setting = trial.suggest_float(name, low, high)
        score = objective.score(policy.at(setting))
        _record(trial, score)
        trial.set_user_attr("trusted", is_trusted(policy.name, setting))
        log_trial(
            LAYER_SERVICE,
            {"policy": policy.name, name: setting},
            _metrics(score),
        )
        return score.cost_per_unit_demand

    study = make_study(f"{LAYER_SERVICE}-{policy.name}", seed)
    return run_study(study, run, trials, enqueue=[{name: shipped}] if shipped is not None else [])


def _shipped_setting(policy: Policy) -> float | None:
    """The setting this policy ships at today, so the study starts from the baseline.

    The two newsvendor policies ship with no setting at all: the critical ratio picks
    their quantile per series from the expiry risk, so there is no single number to
    enqueue. Their shipped cost is scored separately and reported beside the study.
    """
    if policy.name == MEAN_PLUS_SAFETY:
        return policy.safety_days
    if policy.name == LAST_WEEK:
        return policy.multiplier
    return None


def is_trusted(policy: str, setting: float) -> bool:
    """Whether a setting reads a part of the forecast distribution Phase 3 validated.

    Only the newsvendor policies read a quantile at all. Below the floor the read
    lands between the 10th and 50th fitted percentiles, where Phase 3 measured the
    calibration as poor and could not fix it with a conformal offset.
    """
    if policy not in (NEWSVENDOR_RAW, NEWSVENDOR_RECOVERED):
        return True
    return setting >= TRUSTED_QUANTILE_FLOOR


def _record(trial: optuna.Trial, score: Score) -> None:
    trial.set_user_attr("fill_rate", score.fill_rate)
    trial.set_user_attr("waste_rate", score.waste_rate)
    trial.set_user_attr("fold_spread", score.spread)
    for fold, value in score.per_fold.items():
        trial.set_user_attr(f"cost_{fold}", value)


def _metrics(score: Score) -> dict[str, float]:
    return {
        "cost_per_unit_demand": score.cost_per_unit_demand,
        "fill_rate": score.fill_rate,
        "waste_rate": score.waste_rate,
        "fold_spread": score.spread,
        **{f"cost_{fold}": value for fold, value in score.per_fold.items()},
    }


def best_trusted(study: optuna.Study) -> optuna.trial.FrozenTrial | None:
    """The cheapest trial that stayed inside the validated part of the quantile grid.

    Reported next to the cheapest trial overall. When the two differ, the honest
    answer is to say so and to prefer a policy that does not read a quantile at all;
    `TRUSTED_QUANTILE_FLOOR` and ADR 0007 are why.
    """
    done = [
        trial
        for trial in study.trials
        if trial.value is not None and trial.user_attrs.get("trusted", True)
    ]
    return min(done, key=lambda trial: trial.value or math.inf) if done else None


# --------------------------------------------------------------------------------
# Layer 2: the supply parameters that are decisions
# --------------------------------------------------------------------------------

# Shelf life and lead time are left out on purpose. They are physical facts about a
# product and its supplier rather than something a grocer picks, so sweeping them is
# sensitivity analysis and tuning them would be fitting an assumption to an outcome.
# The case pack and the order cap are choices: a buyer picks a pack size when the
# item is set up, and the cap is a control the planner sets.
SUPPLY_SPACE: dict[str, tuple[float, float]] = {
    "case_pack": (0.1, 2.0),
    "max_order_demand_multiple": (1.5, 8.0),
}


def supply_study(
    objective: Objective,
    policy: Policy,
    trials: int = TRIALS[LAYER_SUPPLY],
    seed: int = 7,
) -> optuna.Study:
    """Tune the pack and the cap with the service level already fixed.

    The order-up-to levels are computed once: neither parameter changes them, both
    are applied to the gap between the level and the position. Only the shelf is
    re-run per trial, which is a few hundredths of a second.
    """
    cached = objective.targets(policy)
    shipped = objective.plan

    def run(trial: optuna.Trial) -> float:
        pack = trial.suggest_float("case_pack", *SUPPLY_SPACE["case_pack"], log=True)
        cap = trial.suggest_float(
            "max_order_demand_multiple", *SUPPLY_SPACE["max_order_demand_multiple"]
        )
        plan = replace(shipped, case_pack=pack, max_order_demand_multiple=cap)
        score = objective.score_targets(policy, cached, plan)
        _record(trial, score)
        log_trial(
            LAYER_SUPPLY,
            {"policy": policy.name, "case_pack": pack, "max_order_demand_multiple": cap},
            _metrics(score),
        )
        return score.cost_per_unit_demand

    study = make_study(f"{LAYER_SUPPLY}-{policy.name}", seed)
    enqueue = [
        {
            "case_pack": shipped.case_pack,
            "max_order_demand_multiple": shipped.max_order_demand_multiple,
        }
    ]
    return run_study(study, run, trials, enqueue=enqueue)


# --------------------------------------------------------------------------------
# Layer 3: the model
# --------------------------------------------------------------------------------

# Searched around the shipped configuration rather than across everything LightGBM
# exposes. Phase 3 measured where the model's gain comes from: the 28-day and 14-day
# rolling means carry 61.1% of it between them, which is a recent-level model with a
# discount adjustment. There is not much structure left for extra capacity to find,
# and a budget of eight trials is better spent near a configuration that works than
# scattered across one that does not.
MODEL_SPACE: dict[str, Any] = {
    "num_leaves": (15, 255),
    "learning_rate": (0.02, 0.2),
    "n_estimators": (200, 800),
    "min_child_samples": (20, 200),
    "colsample_bytree": (0.6, 1.0),
    "subsample": (0.6, 1.0),
}


def model_params(trial: optuna.Trial) -> dict[str, Any]:
    """One candidate LightGBM configuration."""
    return {
        "num_leaves": trial.suggest_int("num_leaves", *MODEL_SPACE["num_leaves"], log=True),
        "learning_rate": trial.suggest_float(
            "learning_rate", *MODEL_SPACE["learning_rate"], log=True
        ),
        "n_estimators": trial.suggest_int("n_estimators", *MODEL_SPACE["n_estimators"], step=100),
        "min_child_samples": trial.suggest_int(
            "min_child_samples", *MODEL_SPACE["min_child_samples"], log=True
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", *MODEL_SPACE["colsample_bytree"]
        ),
        "subsample": trial.suggest_float("subsample", *MODEL_SPACE["subsample"]),
    }


@dataclass
class ModelFit:
    """One candidate model's output on one fold: what it predicted and what it cost."""

    fold: str
    predictions: pl.DataFrame
    pinball: float


def refit_fold(
    panel: pl.DataFrame,
    classes: pl.DataFrame,
    fold: Any,
    params: dict[str, Any],
    target: str = "demand_recovered",
) -> pl.DataFrame:
    """Refit one arm of one fold under a candidate configuration, calibrated.

    The same path `backtest._fit_arm` takes, so a trial is scored against the
    pipeline that would actually ship: fit on the fold's fit origins, calibrate the
    conformal offsets on its held-out week, predict the scored week. Nothing in a
    trial sees the week it is scored on.
    """
    from fresh import features
    from fresh.forecast import Conformal, GbmConfig, QuantileGbm

    train = features.build(panel, fold.fit_origins, target, classes)
    names = features.feature_names(train)
    model = QuantileGbm(params=GbmConfig(**params)).fit(train, names)
    calibration = features.build(panel, fold.calibration_origins, target, classes)
    conformal = Conformal().fit(model.predict(calibration))
    scored = features.at_origin(panel, fold.origin, target, classes=classes)
    predicted = conformal.apply(model.predict(scored))
    # Every model is scored against recovered demand whatever it was trained on; that
    # is the ablation's rule and it has to hold for a tuning trial as well.
    return predicted.with_columns(pl.col("demand_recovered").alias("y_true"))


def pinball(predictions: pl.DataFrame, quantiles: tuple[float, ...] = QUANTILES) -> float:
    """Mean pinball loss over the fitted quantiles, on in-stock days only.

    In-stock days because a censored day's truth is itself a recovery estimate, which
    is the same subset the Phase 3 headline is reported on. The brief allows pinball
    loss as the objective for this layer; it is logged for every trial either way, so
    the two objectives can be compared rather than argued about.
    """
    clean = predictions.filter(pl.col("oos_hours_window") == 0)
    if clean.is_empty():
        return math.nan
    losses = []
    for quantile in quantiles:
        error = pl.col("y_true") - pl.col(quantile_column(quantile))
        losses.append(
            clean.select(
                pl.when(error >= 0)
                .then(quantile * error)
                .otherwise((quantile - 1.0) * error)
                .mean()
            ).item()
        )
    return float(sum(losses) / len(losses))


__all__ = [
    "EVAL_SET",
    "LAYERS",
    "LAYER_MODEL",
    "LAYER_SERVICE",
    "LAYER_SUPPLY",
    "MODEL_SPACE",
    "SEARCH_SPACE",
    "SUPPLY_SPACE",
    "TRIALS",
    "TUNING_FOLDS",
    "ModelFit",
    "Objective",
    "Score",
    "best_trusted",
    "build_objective",
    "is_trusted",
    "log_trial",
    "make_study",
    "model_params",
    "pinball",
    "pool",
    "refit_fold",
    "run_study",
    "service_level_study",
    "supply_study",
    "tracking",
    "trial_rows",
]
