"""Forecast accuracy, reported the way an inventory decision needs it.

Five numbers, because no single one is enough here:

* **WAPE** — absolute error as a share of the demand that happened. Comparable
  across series of very different size, which matters when a store-product sells
  0.02 units a day and another sells 40.
* **MASE** — the same error against what a seasonal naive forecast would have made.
  Below 1 means the model beat "same weekday last week"; above 1 means it did not,
  whatever its WAPE says.
* **Bias** — signed, as a share of demand. The whole point of Phase 2 was that
  training on censored sales biases a forecaster low, so an unsigned metric would
  hide the result this project exists to show.
* **Pinball loss** — scores the whole quantile set rather than the middle of it.
* **Coverage** — whether an interval meant to hold 80% of outcomes holds 80%.

Coverage is also reported one-sided, per quantile, because that is the number a
reorder policy actually uses: ordering up to the 90th percentile is a bet that
demand lands at or below it 90% of the time.
"""

from __future__ import annotations

from datetime import date as Date

import polars as pl

from fresh import logs

log = logs.get("metrics")

QUANTILES = (0.1, 0.5, 0.8, 0.9, 0.95)
# The two-sided interval the quantile set supports. A 95% two-sided interval would
# need a 0.025 lower quantile, which is not in the set; the one-sided coverage of
# q95 is reported instead, and that is the number a service level is set from.
INTERVAL = (0.1, 0.9)
POINT_QUANTILE = 0.5

SEASONAL_PERIOD = 7


def quantile_column(quantile: float) -> str:
    return f"q{int(round(quantile * 100)):02d}"


def seasonal_naive_scale(
    panel: pl.DataFrame,
    target: str,
    up_to: Date,
    period: int = SEASONAL_PERIOD,
) -> pl.DataFrame:
    """Per series, the mean absolute change over `period` days: the MASE denominator.

    Computed only on days up to the forecast origin, so the scale a model is judged
    against never contains the days it is judged on.
    """
    history = panel.filter(pl.col("date") <= up_to).sort("series_id", "date")
    return (
        history.with_columns(
            (pl.col(target) - pl.col(target).shift(period).over("series_id")).abs().alias("_step")
        )
        .group_by("series_id")
        .agg(pl.col("_step").mean().alias("mase_scale"))
    )


def _pinball(quantile: float) -> pl.Expr:
    error = pl.col("y_true") - pl.col(quantile_column(quantile))
    return pl.when(error >= 0).then(quantile * error).otherwise((quantile - 1.0) * error).mean()


def _aggregations(quantiles: tuple[float, ...]) -> list[pl.Expr]:
    truth = pl.col("y_true")
    point = pl.col(quantile_column(POINT_QUANTILE))
    error = point - truth
    low, high = (quantile_column(q) for q in INTERVAL)

    aggregations = [
        pl.len().alias("days"),
        pl.col("series_id").n_unique().alias("series"),
        truth.mean().alias("mean_demand"),
        point.mean().alias("mean_forecast"),
        (error.abs().sum() / truth.sum()).alias("wape"),
        (error.sum() / truth.sum()).alias("bias"),
        # Series whose demand never moves week to week have a zero scale and no
        # defined MASE. Dropping them is right: there is nothing there to be better
        # or worse than.
        (error.abs() / pl.col("mase_scale")).filter(pl.col("mase_scale") > 0).mean().alias("mase"),
    ]
    # Interval coverage needs both ends of the interval. A caller scoring the median
    # alone gets the point metrics and no coverage column, rather than an error about
    # a quantile it never asked for.
    if set(INTERVAL) <= set(quantiles):
        aggregations.append(
            ((truth >= pl.col(low)) & (truth <= pl.col(high)))
            .mean()
            .alias(f"coverage_{int((INTERVAL[1] - INTERVAL[0]) * 100)}")
        )
    aggregations += [_pinball(q).alias(f"pinball_{quantile_column(q)}") for q in quantiles]
    # Summed inside the aggregation and divided afterwards: a horizontal mean of
    # aggregate expressions is not available inside group_by.
    aggregations.append(pl.sum_horizontal([_pinball(q) for q in quantiles]).alias("_pinball_sum"))
    aggregations += [
        (truth <= pl.col(quantile_column(q))).mean().alias(f"below_{quantile_column(q)}")
        for q in quantiles
    ]
    return aggregations


def score(
    predictions: pl.DataFrame,
    by: tuple[str, ...] = (),
    quantiles: tuple[float, ...] = QUANTILES,
    label: str = "all",
) -> pl.DataFrame:
    """Score a prediction table, optionally grouped.

    `predictions` needs `y_true`, `mase_scale`, `series_id` and one column per
    quantile. Anything in `by` becomes a grouping column.
    """
    missing = [
        quantile_column(q) for q in quantiles if quantile_column(q) not in predictions.columns
    ]
    if missing:
        raise ValueError(f"prediction table is missing quantile columns: {missing}")

    aggregations = _aggregations(quantiles)
    scored = (
        predictions.group_by(by).agg(aggregations)
        if by
        else predictions.select(aggregations).with_columns(pl.lit("all").alias("_group"))
    )
    scored = scored.with_columns(
        (pl.col("_pinball_sum") / len(quantiles)).alias("pinball_mean")
    ).drop("_pinball_sum")
    if not by:
        scored = scored.drop("_group")
    return scored.with_columns(pl.lit(label).alias("subset")).sort(list(by) if by else "days")


def compare(
    predictions: dict[str, pl.DataFrame],
    by: tuple[str, ...] = (),
    quantiles: tuple[float, ...] = QUANTILES,
    label: str = "all",
) -> pl.DataFrame:
    """Score several models over the same rows and stack the results."""
    parts = [
        score(table, by=by, quantiles=quantiles, label=label).with_columns(
            pl.lit(name).alias("model")
        )
        for name, table in predictions.items()
    ]
    stacked = pl.concat(parts)
    columns = ["model", "subset", *by]
    return stacked.select(columns + [c for c in stacked.columns if c not in columns])


def clean_and_censored(predictions: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Split a prediction table by whether the day being forecast was censored.

    An evaluation day that ran out of stock has censored truth of its own, recovered
    rather than observed. Scoring on it measures agreement with a recovery estimate,
    not with demand. The clean subset is the honest headline and the censored subset
    is reported beside it rather than dropped.
    """
    return {
        "in_stock_days": predictions.filter(pl.col("oos_hours_window") == 0),
        "stockout_days": predictions.filter(pl.col("oos_hours_window") > 0),
    }
