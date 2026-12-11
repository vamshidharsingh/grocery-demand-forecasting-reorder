"""Hierarchical reconciliation: make the store-category totals and the series agree.

Forecast 50,000 series one at a time and their sum will not equal a forecast of the
store-category they belong to. Reconciliation splits the difference, and MinT splits
it in proportion to how wrong each forecast usually is, so a series the model
forecasts well is moved less than one it does not.

The hierarchy here is one level deep: each store-product series has exactly one
parent, its store and first-level category. With a single parent per series and a
diagonal error-covariance estimate, MinT has a closed form and needs no matrix
inversion at all:

    reconciled_b = base_b + (w_b / sum of w in the group) * (parent - sum of base)

`w_b` is the series' own squared forecast error on a held-out window. A full MinT
would use the off-diagonal covariances between series as well; estimating a
50,000-square covariance from 90 days is not possible, and shrinking it to its
diagonal is the standard practical answer rather than a shortcut taken here.

Whether any of this helps is a question, not an assumption. `compare()` scores the
bottom level before and against after, and the ADR records the answer either way.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date as Date

import numpy as np
import polars as pl

from fresh import features, logs
from fresh.config import DataConfig, data_config
from fresh.forecast import QuantileGbm
from fresh.metrics import POINT_QUANTILE, quantile_column
from fresh.recover import as_float

log = logs.get("reconcile")

PARENT_KEYS = ("store_id", "first_category_id")
POINT = quantile_column(POINT_QUANTILE)
# A group of one has nothing to reconcile: its parent and its only child are the
# same series forecast twice.
MIN_GROUP_SIZE = 2


def parent_panel(panel: pl.DataFrame, keys: tuple[str, ...] = PARENT_KEYS) -> pl.DataFrame:
    """Daily demand summed to the parent level, shaped like the series panel.

    The aggregate is forecast by the same model on the same features, so the two
    levels are comparable. Covariates that are a property of the day survive the
    aggregation unchanged; the ones that vary within a group are averaged.
    """
    grouped = (
        panel.group_by([*keys, "date"])
        .agg(
            pl.col("demand_recovered").sum().alias("demand_recovered"),
            pl.col("sale_recorded").sum().alias("sale_recorded"),
            pl.col("oos_hours_window").mean().alias("oos_hours_window"),
            pl.col("is_censored").mean().gt(0).alias("is_censored"),
            pl.first("weekday").alias("weekday"),
            pl.first("holiday_flag").alias("holiday_flag"),
            pl.col("activity_flag").mean().alias("activity_flag"),
            pl.col("discount_clean").mean().alias("discount_clean"),
            pl.col("on_discount").mean().alias("on_discount"),
            pl.first("city_id").alias("city_id"),
            pl.first("split").alias("split"),
            pl.len().alias("children"),
        )
        .sort([*keys, "date"])
    )
    identifiers = grouped.select(keys).unique().sort(keys).with_row_index("series_id")
    return (
        grouped.join(identifiers, on=list(keys), how="inner")
        .with_columns(
            pl.col("series_id").cast(pl.UInt32),
            pl.col("first_category_id").alias("second_category_id"),
            pl.lit(0, dtype=pl.Int64).alias("product_id"),
        )
        .sort("series_id", "date")
    )


@dataclass
class Reconciler:
    """MinT with a diagonal weight matrix, fitted on held-out forecast errors."""

    keys: tuple[str, ...] = PARENT_KEYS
    weights: pl.DataFrame | None = None

    def fit(self, calibration: pl.DataFrame) -> Reconciler:
        """Weights from each series' mean squared error on a window it never trained on."""
        self.weights = (
            calibration.with_columns(
                ((pl.col(POINT) - pl.col("y_true")) ** 2).alias("squared_error")
            )
            .group_by("series_id")
            .agg(pl.col("squared_error").mean().alias("weight"))
            # A series the model nails on the calibration window would otherwise take
            # none of the adjustment and the group's discrepancy would pile onto its
            # neighbours. The floor keeps every weight positive and finite.
            .with_columns(pl.col("weight").clip(lower_bound=1e-6))
        )
        log.info(
            "reconciler fitted",
            series=self.weights.height,
            median_weight=as_float(self.weights["weight"].median()),
        )
        return self

    def apply(
        self,
        base: pl.DataFrame,
        parent: pl.DataFrame,
        membership: pl.DataFrame,
    ) -> pl.DataFrame:
        """Move each series' median forecast towards agreeing with its parent's."""
        if self.weights is None:
            raise RuntimeError("call fit before apply")

        joined = (
            base.join(membership, on="series_id", how="inner")
            .join(self.weights, on="series_id", how="left")
            .with_columns(pl.col("weight").fill_null(1.0))
        )
        totals = joined.group_by([*self.keys, "date"]).agg(
            pl.col(POINT).sum().alias("_bottom_sum"),
            pl.col("weight").sum().alias("_weight_sum"),
            pl.len().alias("_group_size"),
        )
        # The membership table's series_id is the child's. The parent frame is keyed
        # by the parent's own id, so the lookup has to go through parent_series_id or
        # a child whose id happens to match a parent's is silently joined to it.
        parent_keys = membership.select(
            pl.col("parent_series_id").alias("series_id"), *self.keys
        ).unique()
        # The forecast frame carries the parent's own category columns, which would
        # collide with the group keys, so only the three columns needed are kept.
        parent_point = (
            parent.select("series_id", "date", POINT)
            .join(parent_keys, on="series_id", how="inner")
            .select([*self.keys, "date", pl.col(POINT).alias("_parent")])
        )
        adjusted = (
            joined.join(totals, on=[*self.keys, "date"], how="left")
            .join(parent_point, on=[*self.keys, "date"], how="left")
            .with_columns(
                pl.when(
                    pl.col("_parent").is_not_null()
                    & (pl.col("_group_size") >= MIN_GROUP_SIZE)
                    & (pl.col("_weight_sum") > 0)
                )
                .then(
                    pl.col(POINT)
                    + pl.col("weight")
                    / pl.col("_weight_sum")
                    * (pl.col("_parent") - pl.col("_bottom_sum"))
                )
                .otherwise(pl.col(POINT))
                .clip(lower_bound=0.0)
                .alias("_reconciled")
            )
        )
        moved = as_float((adjusted["_reconciled"] - adjusted[POINT]).abs().sum()) / max(
            as_float(adjusted[POINT].abs().sum()), 1e-9
        )
        adjusted = adjusted.with_columns(pl.col("_reconciled").alias(POINT))
        log.info("reconciled", rows=adjusted.height, share_of_forecast_moved=moved)
        return adjusted.select(base.columns)


def membership(panel: pl.DataFrame, keys: tuple[str, ...] = PARENT_KEYS) -> pl.DataFrame:
    """Which parent each series belongs to, and the parent's own synthetic id."""
    children = panel.select("series_id", *keys).unique().sort("series_id")
    parents = panel.select(keys).unique().sort(keys).with_row_index("parent_series_id")
    return children.join(parents, on=list(keys), how="inner")


def run(
    panel: pl.DataFrame,
    classes: pl.DataFrame,
    fit_origins: list[Date],
    calibration_origins: list[Date],
    origin: Date,
    base: pl.DataFrame,
    config: DataConfig | None = None,
) -> pl.DataFrame:
    """Forecast the parent level, then reconcile the series forecasts to it.

    Reuses the same feature builder and the same model class on the aggregated
    panel, so any difference in the result comes from the hierarchy rather than from
    one level getting a better model than the other.
    """
    config = config or data_config()
    parents = parent_panel(panel)
    parent_train = features.build(parents, fit_origins, "demand_recovered")
    model = QuantileGbm(quantiles=(POINT_QUANTILE,)).fit(
        parent_train, features.feature_names(parent_train)
    )
    parent_forecast = model.predict(features.at_origin(parents, origin, "demand_recovered"))

    links = membership(panel)
    parent_links = links.select(
        pl.col("parent_series_id").alias("series_id"), *PARENT_KEYS
    ).unique()
    calibration_base = base.filter(pl.col("origin").is_in(calibration_origins))
    if calibration_base.is_empty():
        raise ValueError("no calibration rows: reconciliation weights cannot be fitted")

    reconciler = Reconciler().fit(calibration_base)
    return reconciler.apply(
        base.filter(pl.col("origin") == origin),
        parent_forecast.join(parent_links, on="series_id", how="inner"),
        links,
    )


def compare(before: pl.DataFrame, after: pl.DataFrame, label: str = "all") -> pl.DataFrame:
    """Bottom-level accuracy with and without reconciliation, on the same rows.

    Only the median is reconciled, so only the median is scored: the other quantiles
    are untouched and comparing them would report a difference of exactly zero.
    """
    from fresh import metrics

    return metrics.compare(
        {"base": before, "reconciled": after},
        quantiles=(POINT_QUANTILE,),
        label=label,
    )


def experiment(
    config: DataConfig | None = None,
    fold_index: int = 0,
) -> pl.DataFrame:
    """Measure reconciliation against leaving the forecasts alone, on one fold.

    Reconciliation is not in the default pipeline, because this is what it scores.
    The command stays so the claim in the decision record can be re-run rather than
    taken on trust. Only the median is fitted here: the comparison is about the
    point forecast, and fitting five quantiles to answer it would cost five times
    as long for no extra information.
    """
    from fresh import backtest, metrics

    config = config or data_config()
    panel = features.panel(config=config)
    classes = features.demand_classes("train", config)
    fold = backtest.folds(panel, count=fold_index + 1, config=config)[fold_index]

    train = features.build(panel, fold.fit_origins, "demand_recovered", classes)
    bottom = QuantileGbm(quantiles=(POINT_QUANTILE,)).fit(train, features.feature_names(train))
    base = pl.concat(
        [
            bottom.predict(features.at_origin(panel, origin, "demand_recovered", classes=classes))
            for origin in [*fold.calibration_origins, fold.origin]
        ],
        how="vertical",
    )
    after = run(
        panel,
        classes,
        fold.fit_origins,
        fold.calibration_origins,
        fold.origin,
        base,
        config,
    )
    before = base.filter(pl.col("origin") == fold.origin)

    scale = metrics.seasonal_naive_scale(panel, "demand_recovered", fold.origin)
    before = before.join(scale, on="series_id", how="left")
    after = after.join(scale, on="series_id", how="left")
    scored = pl.concat(
        [
            compare(
                metrics.clean_and_censored(before)[subset],
                metrics.clean_and_censored(after)[subset],
                subset,
            )
            for subset in ("in_stock_days", "stockout_days")
        ]
    ).with_columns(pl.lit(fold.name).alias("fold"))
    log.info("reconciliation experiment scored", fold=fold.name, rows=before.height)
    return scored


def coherence(
    predictions: pl.DataFrame,
    parent: pl.DataFrame,
    links: pl.DataFrame,
    keys: tuple[str, ...] = PARENT_KEYS,
) -> float:
    """How far the series forecasts are from summing to their parent's, as a share.

    Zero means the two levels tell the same story. This is what reconciliation buys
    even when it does not improve accuracy: a plan that adds up.

    Groups with a single child are left out, because reconciliation leaves them
    alone: with one child there is nothing to share a discrepancy between, and
    setting the child to the parent would throw away the model fitted on the series
    itself in favour of a model fitted on an aggregate of one.
    """
    bottom = (
        predictions.join(links, on="series_id", how="inner")
        .group_by([*keys, "date"])
        .agg(pl.col(POINT).sum().alias("bottom"), pl.len().alias("children"))
        .filter(pl.col("children") >= MIN_GROUP_SIZE)
    )
    parent_links = links.select(pl.col("parent_series_id").alias("series_id"), *keys).unique()
    top = (
        parent.select("series_id", "date", POINT)
        .join(parent_links, on="series_id", how="inner")
        .select([*keys, "date", pl.col(POINT).alias("top")])
    )
    joined = bottom.join(top, on=[*keys, "date"], how="inner")
    if joined.is_empty():
        return float("nan")
    return float(np.abs(joined["bottom"].to_numpy() - joined["top"].to_numpy()).sum()) / max(
        as_float(joined["top"].abs().sum()), 1e-9
    )
