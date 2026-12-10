"""Choose a recovery method by hiding demand we already know.

Recovered demand cannot be checked against truth, because the truth on a stockout day
was never recorded. It can be checked on days that were *not* censored: take a fully
in-stock day, blank out some of its hours the way a real stockout would, run a
recoverer on what is left, and compare the answer to the total that was actually sold.

The masks are not drawn from a model of stockouts. Each one is a real
`hours_stock_status` array, copied from a censored day in the same product category,
so the number of hours lost and where they fall in the day match what the data does
rather than what a tidy assumption would do.

Three things keep the test honest:

* Masked days are masked *before* either method is fitted, so a day under test looks
  censored to the fit and contributes nothing to the intraday profile it is scored
  against. Without this the profile would be fitted on the answer.
* Masking blanks the hour completely, while a real out-of-stock hour still records a
  sale 2.92% of the time. The test is therefore slightly harsher than reality.
* Clean days are not a random sample of days. Stockouts strike the busiest days, so
  the days available for this test are quieter than the days recovery is used on.
  The test ranks the methods; it does not estimate the error they will make in
  production, and the ADR says so.

Series are sampled stratified by demand class. 88.2% of series are smooth, so an
unstratified sample would measure the smooth case three times over and leave the
intermittent and lumpy classes to a handful of series.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fresh import logs
from fresh.classify import CLASSES, classify
from fresh.config import DataConfig, data_config, settings
from fresh.recover import (
    BASELINE_LABEL,
    METHODS,
    DemandRecoverer,
    Method,
    as_float,
    hour_matrix,
    window_mask,
)

log = logs.get("masking")

# Reported alongside the four Syntetos-Boylan classes: series with too few days of
# demand to classify are a real part of the catalogue and recovery runs on them too.
SAMPLED_CLASSES = (*CLASSES, "too_sparse")


@dataclass
class MaskedSplit:
    """A copy of the sampled rows with some clean days censored, and the truth."""

    frame: pl.DataFrame
    truth: pl.DataFrame  # row, series_id, demand_class, true_total, masked_hours


def sample_series(frame: pl.LazyFrame, config: DataConfig | None = None) -> pl.DataFrame:
    """Up to `masking_series_per_class` series from each demand class, seeded."""
    config = config or data_config()
    per_class = config.recovery.masking_series_per_class
    classified = classify(frame, "sale_amount", config).select("series_id", "demand_class")
    parts = []
    for name in SAMPLED_CLASSES:
        pool = classified.filter(pl.col("demand_class") == name)
        if pool.is_empty():
            continue
        parts.append(
            pool
            if pool.height <= per_class
            else pool.sample(n=per_class, seed=settings().seed, shuffle=True)
        )
    sampled = pl.concat(parts).sort("series_id")
    log.info(
        "series sampled",
        per_class_target=per_class,
        sampled=sampled.height,
        of=classified.height,
        by_class={
            row["demand_class"]: row["n"]
            for row in sampled.group_by("demand_class")
            .agg(pl.len().alias("n"))
            .iter_rows(named=True)
        },
    )
    return sampled


def _donor_pools(
    status: NDArray[np.bool_],
    category: NDArray[np.int64],
    window: NDArray[np.bool_],
) -> tuple[dict[int, NDArray[np.intp]], NDArray[np.intp]]:
    """Row indices of censored days, per category and overall, to copy masks from."""
    censored = (status & window).any(axis=1)
    rows = np.flatnonzero(censored)
    pools = {
        int(cat): rows[category[rows] == cat] for cat in np.unique(category[rows]).astype(np.int64)
    }
    return pools, rows


def build_masked(
    sampled_rows: pl.DataFrame,
    classes: pl.DataFrame,
    config: DataConfig | None = None,
) -> MaskedSplit:
    """Mask a seeded set of clean days with real stockout patterns from the same category."""
    config = config or data_config()
    recovery = config.recovery
    window = window_mask(config)
    rng = np.random.default_rng(settings().seed)

    table = sampled_rows.with_row_index("row")
    sale = hour_matrix(table["hours_sale"]).astype(np.float64)
    status = hour_matrix(table["hours_stock_status"]).astype(np.bool_)
    series = table["series_id"].to_numpy().astype(np.int64)
    category = table["first_category_id"].to_numpy().astype(np.int64)
    totals = (sale * window).sum(axis=1)
    clean = ~(status & window).any(axis=1)

    pools, global_pool = _donor_pools(status, category, window)
    if global_pool.size == 0:
        raise ValueError("no censored days to copy stockout patterns from")

    # Candidate test days: fully in stock and not a zero-sales day. A day that sold
    # nothing has nothing to hide and would score every method as perfect.
    candidates = np.flatnonzero(clean & (totals > 0))
    chosen: list[int] = []
    order = np.argsort(series[candidates], kind="stable")
    ordered = candidates[order]
    edges = np.flatnonzero(np.diff(series[ordered])) + 1
    for block in np.split(ordered, edges):
        if block.size == 0:
            continue
        take = min(block.size, recovery.masking_days_per_series)
        chosen.extend(rng.choice(block, size=take, replace=False).tolist())
    test_rows = np.array(sorted(chosen), dtype=np.intp)
    if test_rows.size == 0:
        raise ValueError("no fully in-stock days with sales to mask")

    masked_sale = sale.copy()
    masked_status = status.copy()
    for row in test_rows:
        pool = pools.get(int(category[row]), global_pool)
        if pool.size == 0:
            pool = global_pool
        donor = status[rng.choice(pool)] & window
        masked_status[row] = donor
        masked_sale[row] = np.where(donor, 0.0, sale[row])

    frame = table.select("row", "series_id", "first_category_id").with_columns(
        # Cast back to the list dtype the curated table uses, so a masked frame is
        # interchangeable with a real one everywhere downstream.
        pl.Series("hours_sale", masked_sale).cast(pl.List(pl.Float64)),
        pl.Series("hours_stock_status", masked_status.astype(np.int64)).cast(pl.List(pl.Int64)),
    )
    truth = (
        pl.DataFrame(
            {
                "row": test_rows.astype(np.uint32),
                "series_id": series[test_rows],
                "true_total": totals[test_rows],
                "masked_hours": (masked_status[test_rows] & window).sum(axis=1).astype(np.int32),
            }
        )
        .join(classes, on="series_id", how="left")
        .with_columns(pl.col("demand_class").fill_null("unclassified"))
    )
    log.info(
        "clean days masked",
        rows=table.height,
        test_days=truth.height,
        series=int(np.unique(series[test_rows]).size),
        mean_masked_hours=as_float(truth["masked_hours"].mean()),
    )
    return MaskedSplit(frame=frame, truth=truth)


def _score(truth: pl.DataFrame, estimate: pl.DataFrame, method: str) -> pl.DataFrame:
    """Bias and WAPE per demand class, and over everything."""
    joined = truth.join(estimate, on="row", how="inner")
    if joined.height != truth.height:
        raise ValueError(f"{method}: {truth.height - joined.height} test days lost in the join")

    aggregations = [
        pl.len().alias("test_days"),
        pl.col("series_id").n_unique().alias("series"),
        pl.col("masked_hours").mean().alias("mean_masked_hours"),
        pl.col("true_total").mean().alias("mean_true_demand"),
        pl.col("estimate").mean().alias("mean_estimated_demand"),
        ((pl.col("estimate") - pl.col("true_total")).sum() / pl.col("true_total").sum()).alias(
            "bias"
        ),
        (
            (pl.col("estimate") - pl.col("true_total")).abs().sum() / pl.col("true_total").sum()
        ).alias("wape"),
    ]
    by_class = joined.group_by("demand_class").agg(aggregations)
    overall = joined.select(aggregations).with_columns(pl.lit("all").alias("demand_class"))
    return (
        pl.concat([by_class, overall.select(by_class.columns)])
        .with_columns(pl.lit(method).alias("method"))
        .select("method", "demand_class", *[c for c in by_class.columns if c != "demand_class"])
    )


def run(
    split: str = "train",
    config: DataConfig | None = None,
    methods: tuple[Method, ...] = METHODS,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Run the masking test. Returns the per-class scores and the per-hour breakdown."""
    from fresh.prepare import scan

    config = config or data_config()
    frame = scan(split, config)
    classes = sample_series(frame, config)
    sampled_rows = (
        frame.filter(pl.col("series_id").is_in(classes["series_id"]))
        .select("series_id", "first_category_id", "hours_sale", "hours_stock_status")
        .collect()
    )
    masked = build_masked(sampled_rows, classes, config)

    # The baseline is doing nothing: the censored total, which is what a forecaster
    # trained on the sales column would treat as demand.
    baseline = masked.frame.select(
        "row",
        pl.Series(
            "estimate", (hour_matrix(masked.frame["hours_sale"]) * window_mask(config)).sum(1)
        ),
    )
    estimates = {BASELINE_LABEL: baseline}
    for method in methods:
        recoverer = DemandRecoverer(method=method, config=config).fit(masked.frame)
        recovered = recoverer.transform(masked.frame)
        estimates[method] = recovered.select("row", pl.col("demand_recovered").alias("estimate"))

    scores = pl.concat([_score(masked.truth, table, name) for name, table in estimates.items()])
    by_hours = pl.concat(
        [_score_by_hours(masked.truth, table, name) for name, table in estimates.items()]
    )
    log.info(
        "masking test complete",
        methods=list(estimates),
        test_days=masked.truth.height,
        best=_best(scores),
    )
    return scores, by_hours


def _score_by_hours(truth: pl.DataFrame, estimate: pl.DataFrame, method: str) -> pl.DataFrame:
    """The same metrics against how much of the day was masked."""
    joined = truth.join(estimate, on="row", how="inner")
    return (
        joined.group_by("masked_hours")
        .agg(
            pl.len().alias("test_days"),
            pl.col("true_total").mean().alias("mean_true_demand"),
            pl.col("estimate").mean().alias("mean_estimated_demand"),
            ((pl.col("estimate") - pl.col("true_total")).sum() / pl.col("true_total").sum()).alias(
                "bias"
            ),
            (
                (pl.col("estimate") - pl.col("true_total")).abs().sum()
                / pl.col("true_total").sum()
            ).alias("wape"),
        )
        .with_columns(pl.lit(method).alias("method"))
        .sort("masked_hours")
    )


def _best(scores: pl.DataFrame) -> str:
    """The method with the lowest overall WAPE, baseline included.

    If doing nothing wins, recovery is not earning its place and the project should
    say so rather than ship a method that makes the numbers worse.
    """
    overall = scores.filter(pl.col("demand_class") == "all").sort("wape")
    return str(overall["method"][0])


def choose(scores: pl.DataFrame) -> str:
    return _best(scores)
