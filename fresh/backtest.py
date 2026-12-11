"""Rolling-origin backtest, and the ablation the whole project is for.

A random split would be meaningless here. The only honest test of a forecaster is to
stand at a day, use nothing after it, forecast the week ahead and compare. That is
done three times inside the 90 training days, on consecutive non-overlapping weeks.

Each fold has three windows that never touch:

```
   fit origins            calibration        scored week
   ... ─────── o-14 │ o-7 (targets o-6..o) │ o (targets o+1..o+7)
```

The model is fitted on origins up to `o-14`, so its last training target is `o-7`.
Conformal offsets are fitted on the week ending at `o`. Both are strictly before the
week being scored. Nothing in a fold can see its own answer.

The official 7-day evaluation split is touched once, at the end, by `final()`.

**The ablation.** Two identical models are fitted, one whose features and targets
come from recorded sales and one whose come from recovered demand. Both are scored
against recovered demand on days that were fully in stock, where recovered demand and
recorded sales are the same number to the last decimal. The truth is therefore
identical for both arms and the only difference is what each learned from.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date as Date
from datetime import timedelta
from pathlib import Path

import polars as pl

from fresh import features, logs, metrics
from fresh.config import DataConfig, data_config, settings
from fresh.forecast import Conformal, QuantileGbm, ets, moving_average, seasonal_naive, tsb

log = logs.get("backtest")

HORIZON_DAYS = 7
DEFAULT_FOLDS = 3
# Origins kept per fold, newest first. Seven weekly origins is 2.45M training rows
# and about 40 seconds a quantile on this machine; more buys very little.
MAX_FIT_ORIGINS = 6
# Weeks of held-out data the conformal offsets are estimated on. One week is 350,000
# rows but only seven distinct days, so a single quiet or busy week moves every
# offset; two weeks halves that without reaching back into stale demand.
CALIBRATION_ORIGINS = 2
# ETS fits one model per series, so it runs on a stratified sample. TSB runs on the
# whole intermittent and lumpy population, which Phase 2 left at 136 series.
ETS_SERIES_PER_CLASS = 150
SPARSE_CLASSES = ("intermittent", "lumpy")

GLOBAL_MODELS = ("lgbm_recovered", "lgbm_recovered_conformal", "lgbm_raw", "lgbm_raw_conformal")
BASELINE_MODELS = ("seasonal_naive", "moving_average")


def train_split(config: DataConfig) -> str:
    """The split models learn from: the first one listed, which is train."""
    return next(iter(config.source.files))


@dataclass
class Fold:
    """One standing-at-a-day test: what to fit on, what to calibrate on, what to score."""

    name: str
    origin: Date
    fit_origins: list[Date]
    calibration_origins: list[Date]

    @property
    def first_scored_day(self) -> Date:
        return self.origin + timedelta(days=1)

    @property
    def last_scored_day(self) -> Date:
        return self.origin + timedelta(days=HORIZON_DAYS)


def folds(
    panel: pl.DataFrame,
    count: int = DEFAULT_FOLDS,
    config: DataConfig | None = None,
) -> list[Fold]:
    """`count` consecutive weeks at the end of the training split, latest last."""
    config = config or data_config()
    train = panel.filter(pl.col("split") == train_split(config))
    first_day, last_day = train["date"].min(), train["date"].max()
    assert isinstance(first_day, Date) and isinstance(last_day, Date)

    built = []
    for index in reversed(range(count)):
        # The latest fold scores the final week of the training split, so its origin
        # is a week before the last training day. Scoring from the last training day
        # would forecast the evaluation week, which this backtest must not touch.
        origin = last_day - timedelta(days=HORIZON_DAYS * (index + 1))
        built.append(_fold(f"fold_{count - index}", origin, first_day))
    if built[-1].last_scored_day > last_day:
        raise ValueError(
            f"the last fold scores {built[-1].last_scored_day}, past the training split's "
            f"last day {last_day}: the backtest would be reading the evaluation week"
        )
    log.info(
        "folds built",
        folds=len(built),
        windows=[f"{f.first_scored_day}..{f.last_scored_day}" for f in built],
    )
    return built


def _fold(name: str, origin: Date, first_day: Date) -> Fold:
    calibration_origins = features.origin_grid(
        first_day,
        origin - timedelta(days=HORIZON_DAYS),
        step_days=HORIZON_DAYS,
        most_recent=CALIBRATION_ORIGINS,
    )
    if not calibration_origins:
        raise ValueError(f"{name}: no calibration week fits before {origin}")
    fit_origins = features.origin_grid(
        first_day,
        min(calibration_origins) - timedelta(days=HORIZON_DAYS),
        step_days=HORIZON_DAYS,
        most_recent=MAX_FIT_ORIGINS,
    )
    if not fit_origins:
        raise ValueError(f"{name}: no origin at {origin} has enough history behind it")
    return Fold(
        name=name,
        origin=origin,
        fit_origins=fit_origins,
        calibration_origins=calibration_origins,
    )


def _as_truth(predictions: pl.DataFrame) -> pl.DataFrame:
    """Score every model against recovered demand, whatever it was trained on."""
    return predictions.with_columns(pl.col("demand_recovered").alias("y_true"))


def _fit_arm(
    panel: pl.DataFrame,
    classes: pl.DataFrame,
    fold: Fold,
    target: str,
) -> tuple[pl.DataFrame, pl.DataFrame, QuantileGbm]:
    """Fit one arm of the ablation and return its plain and calibrated predictions."""
    train = features.build(panel, fold.fit_origins, target, classes)
    names = features.feature_names(train)
    model = QuantileGbm().fit(train, names)

    calibration = features.build(panel, fold.calibration_origins, target, classes)
    conformal = Conformal().fit(model.predict(calibration))

    scored = features.at_origin(panel, fold.origin, target, classes=classes)
    plain = model.predict(scored)
    return plain, conformal.apply(plain), model


def _sparse_series(classes: pl.DataFrame) -> list[int]:
    return classes.filter(pl.col("demand_class").is_in(SPARSE_CLASSES))["series_id"].to_list()


def _ets_sample(classes: pl.DataFrame) -> list[int]:
    parts = []
    for name in classes["demand_class"].unique().to_list():
        pool = classes.filter(pl.col("demand_class") == name)
        parts.append(
            pool
            if pool.height <= ETS_SERIES_PER_CLASS
            else pool.sample(n=ETS_SERIES_PER_CLASS, seed=settings().seed, shuffle=True)
        )
    return pl.concat(parts)["series_id"].to_list()


def run_fold(
    panel: pl.DataFrame,
    classes: pl.DataFrame,
    fold: Fold,
    config: DataConfig | None = None,
    with_slow_models: bool = True,
    fitted: dict[str, QuantileGbm] | None = None,
) -> dict[str, pl.DataFrame]:
    """Every model's predictions for one fold, keyed by model name."""
    config = config or data_config()
    log.info(
        "fold started",
        fold=fold.name,
        origin=str(fold.origin),
        fit_origins=len(fold.fit_origins),
        scored=f"{fold.first_scored_day}..{fold.last_scored_day}",
    )
    scored_recovered = features.at_origin(panel, fold.origin, "demand_recovered", classes=classes)
    predictions: dict[str, pl.DataFrame] = {
        "seasonal_naive": seasonal_naive(scored_recovered),
        "moving_average": moving_average(scored_recovered),
    }
    plain, calibrated, recovered_model = _fit_arm(panel, classes, fold, "demand_recovered")
    predictions["lgbm_recovered"] = plain
    predictions["lgbm_recovered_conformal"] = calibrated
    raw_plain, raw_calibrated, raw_model = _fit_arm(panel, classes, fold, "sale_recorded")
    predictions["lgbm_raw"] = raw_plain
    predictions["lgbm_raw_conformal"] = raw_calibrated
    if fitted is not None:
        fitted["lgbm_recovered"] = recovered_model
        fitted["lgbm_raw"] = raw_model

    if with_slow_models:
        sparse = _sparse_series(classes)
        if sparse:
            predictions["tsb"] = tsb(
                scored_recovered.filter(pl.col("series_id").is_in(sparse)),
                panel,
                "demand_recovered",
            )
        sample = _ets_sample(classes)
        predictions["ets"] = ets(
            scored_recovered.filter(pl.col("series_id").is_in(sample)),
            panel,
            "demand_recovered",
        )
    return {name: _as_truth(table) for name, table in predictions.items()}


def _attach_scale(
    predictions: dict[str, pl.DataFrame],
    panel: pl.DataFrame,
    origin: Date,
) -> dict[str, pl.DataFrame]:
    scale = metrics.seasonal_naive_scale(panel, "demand_recovered", origin)
    return {
        name: table.join(scale, on="series_id", how="left").with_columns(
            pl.col("mase_scale").fill_null(0.0)
        )
        for name, table in predictions.items()
    }


def _restrict(predictions: dict[str, pl.DataFrame], series: list[int]) -> dict[str, pl.DataFrame]:
    keep = set(series)
    return {
        name: table.filter(pl.col("series_id").is_in(keep)) for name, table in predictions.items()
    }


def score_fold(
    predictions: dict[str, pl.DataFrame],
    fold_name: str,
) -> dict[str, pl.DataFrame]:
    """Score one fold overall, per demand class, per category and per horizon.

    Every table is produced twice, on fully in-stock days and on days a stockout
    touched, because the truth on a censored day is itself a recovery estimate.
    """
    comparable = {
        name: table
        for name, table in predictions.items()
        if name in (*BASELINE_MODELS, *GLOBAL_MODELS)
    }
    subsets = {
        "in_stock_days": pl.col("oos_hours_window") == 0,
        "stockout_days": pl.col("oos_hours_window") > 0,
    }
    out: dict[str, pl.DataFrame] = {}
    for subset, condition in subsets.items():
        rows = {name: table.filter(condition) for name, table in comparable.items()}
        if any(part.is_empty() for part in rows.values()):
            continue
        for suffix, by in (
            ("overall", ()),
            ("by_class", ("demand_class",)),
            ("by_category", ("first_category_id",)),
            ("by_horizon", ("horizon",)),
        ):
            out[f"{subset}_{suffix}"] = metrics.compare(rows, by=by, label=subset).with_columns(
                pl.lit(fold_name).alias("fold")
            )
    return out


def forecasts_dir(config: DataConfig, fold_name: str) -> Path:
    return config.paths.parquet / "forecasts" / fold_name


def save_predictions(
    predictions: dict[str, pl.DataFrame],
    fold_name: str,
    config: DataConfig,
) -> Path:
    """Keep every model's quantiles on disk. Phase 5 replays them through the simulator.

    Written under data/, which is not in Git: these are derived model output, and the
    whole point of the pipeline is that they rebuild from one command.
    """
    out = forecasts_dir(config, fold_name)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.parquet"):
        stale.unlink()
    for name, table in predictions.items():
        table.write_parquet(out / f"{name}.parquet", compression="zstd")
    return out


def run(
    config: DataConfig | None = None,
    count: int = DEFAULT_FOLDS,
    with_slow_models: bool = True,
) -> dict[str, pl.DataFrame]:
    """The whole rolling-origin backtest. Returns the scored tables, stacked."""
    config = config or data_config()
    table = features.panel(config=config)
    classes = features.demand_classes("train", config)
    results: dict[str, pl.DataFrame] = {}
    subset_rows: list[pl.DataFrame] = []

    for fold in folds(table, count, config):
        predictions = _attach_scale(
            run_fold(table, classes, fold, config, with_slow_models), table, fold.origin
        )
        save_predictions(predictions, fold.name, config)
        for key, scored in score_fold(predictions, fold.name).items():
            results[key] = pl.concat([results[key], scored]) if key in results else scored
        if with_slow_models:
            subset_rows.append(_score_subsets(predictions, classes, fold.name))

    if subset_rows:
        results["specialist_models"] = pl.concat(subset_rows)
    log.info("backtest complete", folds=count, tables=len(results))
    return results


def _score_subsets(
    predictions: dict[str, pl.DataFrame],
    classes: pl.DataFrame,
    fold_name: str,
) -> pl.DataFrame:
    """Score the per-series models against the global one on their own series only.

    ETS and TSB each run on a subset, so comparing them to a number computed over all
    50,000 series would be comparing two different questions.
    """
    parts = []
    for specialist, series in (
        ("tsb", _sparse_series(classes)),
        ("ets", _ets_sample(classes)),
    ):
        if specialist not in predictions or not series:
            continue
        contenders = {
            name: predictions[name]
            for name in (specialist, "seasonal_naive", "lgbm_recovered_conformal")
            if name in predictions
        }
        rows = _restrict(contenders, series)
        clean = {
            name: table.filter(pl.col("oos_hours_window") == 0) for name, table in rows.items()
        }
        if any(part.is_empty() for part in clean.values()):
            continue
        parts.append(
            metrics.compare(clean, label="in_stock_days").with_columns(
                pl.lit(specialist).alias("population"),
                pl.lit(fold_name).alias("fold"),
            )
        )
    return pl.concat(parts) if parts else pl.DataFrame()


def final(
    config: DataConfig | None = None,
    with_slow_models: bool = True,
) -> dict[str, pl.DataFrame]:
    """Score the official 7-day evaluation split. Run once, at the end.

    The origin is the last training day, so the whole evaluation week is forecast
    from history that stops before it begins. Fitting and calibration both end inside
    the training split.
    """
    config = config or data_config()
    table = features.panel(config=config)
    classes = features.demand_classes("train", config)
    train_last = table.filter(pl.col("split") == train_split(config))["date"].max()
    first_day = table["date"].min()
    assert isinstance(train_last, Date) and isinstance(first_day, Date)

    fold = _fold("eval", train_last, first_day)
    if fold.last_scored_day != table["date"].max():
        log.warning(
            "evaluation window does not reach the last day of data",
            last_scored=str(fold.last_scored_day),
            last_day=str(table["date"].max()),
        )
    fitted: dict[str, QuantileGbm] = {}
    predictions = _attach_scale(
        run_fold(table, classes, fold, config, with_slow_models, fitted), table, fold.origin
    )
    save_predictions(predictions, "eval", config)
    results = score_fold(predictions, "eval")
    results["feature_importance"] = fitted["lgbm_recovered"].importance()
    if with_slow_models:
        subsets = _score_subsets(predictions, classes, "eval")
        if not subsets.is_empty():
            results["specialist_models"] = subsets
    log.info("evaluation scored", window=f"{fold.first_scored_day}..{fold.last_scored_day}")
    return results
