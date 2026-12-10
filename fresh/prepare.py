"""Raw parquet to a curated daily table, partitioned by city.

Derived columns are limited to things that follow directly from the raw fields.
Anything that needs a fitted model (an intraday profile, recovered demand) belongs
to Phase 2 and is written to its own table, so this step stays re-runnable and cheap.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from fresh import logs
from fresh.config import DataConfig, data_config
from fresh.data import parquet_dir, scan_raw

log = logs.get("prepare")

RAW_COLUMNS = [
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
    "dt",
    "sale_amount",
    "hours_sale",
    "stock_hour6_22_cnt",
    "hours_stock_status",
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
]


def series_index(config: DataConfig | None = None) -> pl.DataFrame:
    """A stable integer id per store-product series, shared across both splits.

    Built from the union of splits and sorted, so the id a series gets does not
    depend on which split is read first or on row order inside a file.
    """
    config = config or data_config()
    key = config.series_key
    frames = [scan_raw(s, config).select(key).unique() for s in config.source.files]
    index = pl.concat(frames).unique().sort(key).with_row_index("series_id").collect()
    log.info("series index built", series=len(index))
    return index


def _derive(frame: pl.LazyFrame, config: DataConfig) -> pl.LazyFrame:
    t_start, t_end = config.trading_hours
    t_count = config.trading_hours_count
    in_stock = pl.col("hours_stock_status").list.eval(1 - pl.element())

    return (
        frame.with_columns(
            pl.col("dt").str.to_date().alias("date"),
        )
        .with_columns(
            pl.col("date").dt.weekday().alias("weekday"),
            pl.col("date").dt.ordinal_day().alias("day_of_year"),
            # The dataset's own annotation window, kept under a name that says what it is.
            pl.col("stock_hour6_22_cnt").cast(pl.Int32).alias("oos_hours_trading"),
            pl.col("hours_stock_status").list.sum().cast(pl.Int32).alias("oos_hours_all"),
            (1.0 - pl.col("stock_hour6_22_cnt") / t_count).alias("in_stock_share_trading"),
            (pl.col("stock_hour6_22_cnt") > 0).alias("is_stockout_day"),
            (pl.col("stock_hour6_22_cnt") == 0).alias("is_clean_day"),
            pl.col("hours_sale")
            .list.slice(t_start, t_end - t_start)
            .list.sum()
            .alias("sale_amount_trading"),
            # When the shelf emptied. Almost every stockout day is in stock at 06:00 and
            # runs out later, so the last in-stock hour carries the signal and the first
            # one is nearly always the window's start.
            in_stock.list.slice(t_start, t_end - t_start)
            .list.reverse()
            .list.arg_max()
            .alias("_last_in_stock_from_end"),
            # Out-of-stock hours that fall after the shelf emptied, rather than a gap in
            # the middle of the day. Mid-day gaps are usually a restock, not a sellout.
            in_stock.list.slice(t_start, t_end - t_start)
            .list.arg_max()
            .alias("_first_in_stock_idx"),
            # discount == 0 means a price of zero, which no store ran. Read as missing.
            pl.when(pl.col("discount") <= config.discount_missing_sentinel)
            .then(None)
            .otherwise(pl.col("discount"))
            .alias("discount_clean"),
            (pl.col("discount") < 1.0).alias("on_discount"),
        )
        .with_columns(
            # arg_max on a 0/1 list returns 0 when every hour is out of stock, so both
            # hour columns must be nulled on a day that never had stock.
            pl.when(pl.col("oos_hours_trading") == t_count)
            .then(None)
            .otherwise(pl.col("_first_in_stock_idx") + t_start)
            .cast(pl.Int32)
            .alias("first_in_stock_hour"),
            pl.when(pl.col("oos_hours_trading") == t_count)
            .then(None)
            .otherwise(t_end - 1 - pl.col("_last_in_stock_from_end"))
            .cast(pl.Int32)
            .alias("last_in_stock_hour"),
        )
        .with_columns(
            # Hours of trading left after the shelf emptied. Zero on a clean day and on a
            # day that was restocked before closing.
            pl.when(pl.col("last_in_stock_hour").is_null())
            .then(t_count)
            .otherwise(t_end - 1 - pl.col("last_in_stock_hour"))
            .cast(pl.Int32)
            .alias("hours_empty_at_close"),
        )
        .drop("_first_in_stock_idx", "_last_in_stock_from_end", "stock_hour6_22_cnt", "dt")
    )


def build(split: str, config: DataConfig | None = None, index: pl.DataFrame | None = None) -> Path:
    """Write the curated daily table for one split, one parquet file per city."""
    config = config or data_config()
    index = index if index is not None else series_index(config)
    out_dir = parquet_dir(split, config)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("city_id=*.parquet"):
        stale.unlink()

    cities = (
        scan_raw(split, config)
        .select("city_id")
        .unique()
        .sort("city_id")
        .collect()["city_id"]
        .to_list()
    )
    rows_total = 0
    for city in cities:
        frame = (
            scan_raw(split, config)
            .select(RAW_COLUMNS)
            .filter(pl.col("city_id") == city)
            .join(index.lazy(), on=config.series_key, how="left")
        )
        table = _derive(frame, config).sort([*config.series_key, "date"]).collect()
        if table["series_id"].null_count():
            raise ValueError(f"{split} city {city}: series_id did not join for every row")
        table.write_parquet(out_dir / f"city_id={city}.parquet", compression="zstd")
        rows_total += table.height

    log.info(
        "curated split written",
        split=split,
        cities=len(cities),
        rows=rows_total,
        mb=sum(p.stat().st_size for p in out_dir.glob("*.parquet")) / 1e6,
    )
    return out_dir


def scan(split: str, config: DataConfig | None = None) -> pl.LazyFrame:
    """Scan the curated table. Pass `cities` through a filter to read a slice."""
    out_dir = parquet_dir(split, config)
    files = sorted(out_dir.glob("city_id=*.parquet"))
    if not files:
        raise FileNotFoundError(f"{out_dir} is empty. Run `fresh data prepare` first.")
    return pl.scan_parquet(files)


def build_all(config: DataConfig | None = None) -> dict[str, Path]:
    config = config or data_config()
    index = series_index(config)
    return {split: build(split, config, index) for split in config.source.files}
