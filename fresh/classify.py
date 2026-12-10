"""Syntetos-Boylan demand classification.

Two numbers per series decide which forecasting method has any chance of working:

* ADI, the average interval between days with demand. High means intermittent.
* CV squared, the squared coefficient of variation of the non-zero demand. High
  means the size of a demand event is unpredictable even when one happens.

The usual cut points are ADI 1.32 and CV squared 0.49, from Syntetos, Boylan and
Croston (2005). They are in `configs/data.yaml` rather than here.

The function takes the value column by name, because the same classification has to
be run twice: once on raw sales in Phase 1, and again on recovered demand once the
censoring is undone. A series can change class between the two, and that change is
itself a result worth reporting.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from fresh import logs
from fresh.config import DataConfig, data_config

log = logs.get("classify")

CLASSES = ("smooth", "erratic", "intermittent", "lumpy")
# Below this many days with demand, ADI and CV squared are too noisy to act on.
MIN_NONZERO_DAYS = 3


def classify(
    frame: pl.LazyFrame,
    value: str = "sale_amount",
    config: DataConfig | None = None,
) -> pl.DataFrame:
    """One row per series: ADI, CV squared and the class."""
    config = config or data_config()
    key = config.series_key
    cuts = config.demand_classes

    nonzero = pl.col(value) > 0
    stats = frame.group_by(key).agg(
        pl.len().alias("days"),
        nonzero.sum().alias("nonzero_days"),
        pl.col(value).filter(nonzero).mean().alias("mean_nonzero"),
        # Sample standard deviation, so a single demand day gives null rather than 0.
        pl.col(value).filter(nonzero).std(ddof=1).alias("std_nonzero"),
        pl.col(value).mean().alias("mean_all"),
        pl.col(value).sum().alias("total"),
        pl.first("series_id").alias("series_id"),
        pl.first("first_category_id").alias("first_category_id"),
        pl.first("city_id").alias("city_id"),
    )

    classified = (
        stats.with_columns(
            pl.when(pl.col("nonzero_days") > 0)
            .then(pl.col("days") / pl.col("nonzero_days"))
            .otherwise(None)
            .alias("adi"),
            pl.when(pl.col("mean_nonzero") > 0)
            .then((pl.col("std_nonzero") / pl.col("mean_nonzero")) ** 2)
            .otherwise(None)
            .alias("cv2"),
        )
        .with_columns(
            pl.when(pl.col("nonzero_days") < MIN_NONZERO_DAYS)
            .then(pl.lit("too_sparse"))
            .when(pl.col("adi").is_null() | pl.col("cv2").is_null())
            .then(pl.lit("too_sparse"))
            .when((pl.col("adi") < cuts.adi_cut) & (pl.col("cv2") < cuts.cv2_cut))
            .then(pl.lit("smooth"))
            .when((pl.col("adi") < cuts.adi_cut) & (pl.col("cv2") >= cuts.cv2_cut))
            .then(pl.lit("erratic"))
            .when((pl.col("adi") >= cuts.adi_cut) & (pl.col("cv2") < cuts.cv2_cut))
            .then(pl.lit("intermittent"))
            .otherwise(pl.lit("lumpy"))
            .alias("demand_class"),
        )
        .sort("series_id")
        .collect()
    )

    shares = (
        classified.group_by("demand_class")
        .agg(pl.len().alias("series"), pl.col("total").sum().alias("volume"))
        .sort("series", descending=True)
    )
    log.info(
        "classified",
        value=value,
        series=classified.height,
        classes={row["demand_class"]: row["series"] for row in shares.iter_rows(named=True)},
    )
    return classified


def write(classified: pl.DataFrame, name: str, config: DataConfig | None = None) -> Path:
    config = config or data_config()
    out_dir = config.paths.reports / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"demand_classes_{name}.parquet"
    classified.write_parquet(path)

    summary = (
        classified.group_by("demand_class")
        .agg(
            pl.len().alias("series"),
            pl.col("total").sum().alias("volume"),
            pl.col("adi").median().alias("median_adi"),
            pl.col("cv2").median().alias("median_cv2"),
        )
        .with_columns(
            (pl.col("series") / classified.height).alias("series_share"),
            (pl.col("volume") / classified["total"].sum()).alias("volume_share"),
        )
        .sort("series", descending=True)
    )
    summary.write_csv(out_dir / f"demand_classes_{name}_summary.csv")
    log.info("classes written", name=name, path=str(path.name))
    return path
