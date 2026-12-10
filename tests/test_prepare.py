"""Derived columns are where a silent off-by-one would poison every later phase.

The hour columns in particular: `last_in_stock_hour` feeds the recovery step, and
being one hour out would shift every recovered demand estimate.
"""

from __future__ import annotations

import polars as pl
import pytest

from fresh.config import DataConfig
from fresh.prepare import build_all, scan, series_index
from tests.conftest import make_day


@pytest.fixture
def prepared(fixture_config: DataConfig) -> pl.LazyFrame:
    build_all(fixture_config)
    return scan("train", fixture_config)


def test_series_ids_are_stable_and_shared_across_splits(fixture_config: DataConfig) -> None:
    first = series_index(fixture_config)
    second = series_index(fixture_config)
    assert first.equals(second)
    assert first["series_id"].to_list() == list(range(first.height))

    build_all(fixture_config)
    train = scan("train", fixture_config).select("store_id", "product_id", "series_id").unique()
    evaluation = (
        scan("eval", fixture_config).select("store_id", "product_id", "series_id").unique()
    )
    joined = train.join(evaluation, on=["store_id", "product_id"], suffix="_eval").collect()
    assert (joined["series_id"] == joined["series_id_eval"]).all()


def test_row_count_and_keys_survive_the_conversion(
    prepared: pl.LazyFrame, fixture_config: DataConfig
) -> None:
    table = prepared.collect()
    assert table.height == 6 * 14
    assert table["series_id"].null_count() == 0
    assert table.select(pl.struct("store_id", "product_id").n_unique()).item() == 6


def test_redundant_raw_columns_are_dropped(prepared: pl.LazyFrame) -> None:
    """`dt` and `stock_hour6_22_cnt` are replaced by `date` and `oos_hours_trading`.
    Keeping both invites code that reads the stale one."""
    columns = prepared.collect_schema().names()
    assert "dt" not in columns and "stock_hour6_22_cnt" not in columns
    assert "date" in columns and "oos_hours_trading" in columns


def test_stockout_columns_match_the_hourly_array(prepared: pl.LazyFrame) -> None:
    table = prepared.collect()
    expected = [sum(row[6:22]) for row in table["hours_stock_status"].to_list()]
    assert table["oos_hours_trading"].to_list() == expected
    assert table["oos_hours_all"].to_list() == [
        sum(row) for row in table["hours_stock_status"].to_list()
    ]
    assert table["is_stockout_day"].to_list() == [n > 0 for n in expected]
    assert table["is_clean_day"].to_list() == [n == 0 for n in expected]


def test_in_stock_share_is_a_fraction_of_the_sixteen_hour_window(
    prepared: pl.LazyFrame,
) -> None:
    table = prepared.collect()
    assert table["in_stock_share_trading"].min() >= 0.0
    assert table["in_stock_share_trading"].max() <= 1.0
    row = table.filter(pl.col("oos_hours_trading") == 5).row(0, named=True)
    assert row["in_stock_share_trading"] == pytest.approx(11 / 16)


def test_sellout_hour_is_the_last_hour_with_stock(fixture_config: DataConfig) -> None:
    """The fixture empties the shelf from 17:00, so the last in-stock hour is 16:00
    and four of the sixteen trading hours remain empty at close."""
    build_all(fixture_config)
    table = scan("train", fixture_config).filter(pl.col("oos_hours_trading") == 5).collect()
    assert table["last_in_stock_hour"].unique().to_list() == [16]
    assert table["first_in_stock_hour"].unique().to_list() == [6]
    # 17..21 are empty, which is the five hours to the close at 21:00.
    assert table["hours_empty_at_close"].unique().to_list() == [5]


def test_clean_days_report_no_empty_hours_at_close(prepared: pl.LazyFrame) -> None:
    clean = prepared.filter(pl.col("is_clean_day")).collect()
    assert clean["hours_empty_at_close"].unique().to_list() == [0]
    assert clean["last_in_stock_hour"].unique().to_list() == [21]


def test_a_day_with_no_stock_at_all_has_null_hours(fixture_config: DataConfig) -> None:
    """arg_max returns 0 on an all-out-of-stock row, which would read as "in stock at
    06:00". Both hour columns must be null instead, and the whole window counts as
    empty at close."""
    path = fixture_config.paths.raw / "train.parquet"
    frame = pl.read_parquet(path)
    blank = make_day(0.0, out_of_stock_hours=tuple(range(24)))
    frame = frame.with_columns(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(pl.lit(blank["hours_stock_status"], dtype=pl.List(pl.Int64)))
        .otherwise(pl.col("hours_stock_status"))
        .alias("hours_stock_status"),
        pl.when(pl.int_range(pl.len()) == 0)
        .then(pl.lit(blank["hours_sale"], dtype=pl.List(pl.Float64)))
        .otherwise(pl.col("hours_sale"))
        .alias("hours_sale"),
        pl.when(pl.int_range(pl.len()) == 0)
        .then(0.0)
        .otherwise(pl.col("sale_amount"))
        .alias("sale_amount"),
        pl.when(pl.int_range(pl.len()) == 0)
        .then(16)
        .otherwise(pl.col("stock_hour6_22_cnt"))
        .cast(pl.Int32)
        .alias("stock_hour6_22_cnt"),
    )
    frame.write_parquet(path)

    build_all(fixture_config)
    row = (
        scan("train", fixture_config)
        .filter(pl.col("oos_hours_trading") == 16)
        .collect()
        .row(0, named=True)
    )
    assert row["first_in_stock_hour"] is None
    assert row["last_in_stock_hour"] is None
    assert row["hours_empty_at_close"] == 16
    assert row["in_stock_share_trading"] == pytest.approx(0.0)


def test_trading_window_sales_never_exceed_the_daily_total(prepared: pl.LazyFrame) -> None:
    table = prepared.collect()
    assert (table["sale_amount_trading"] <= table["sale_amount"] + 1e-9).all()


def test_zero_discount_is_read_as_missing_not_free(fixture_config: DataConfig) -> None:
    path = fixture_config.paths.raw / "train.parquet"
    pl.read_parquet(path).with_columns(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(0.0)
        .otherwise(pl.col("discount"))
        .alias("discount")
    ).write_parquet(path)

    build_all(fixture_config)
    table = scan("train", fixture_config).collect()
    assert table["discount_clean"].null_count() == 1
    assert table["discount"].min() == 0.0


def test_rebuilding_clears_stale_city_files(fixture_config: DataConfig) -> None:
    build_all(fixture_config)
    out = fixture_config.paths.parquet / "train"
    stale = out / "city_id=99.parquet"
    stale.write_bytes((out / "city_id=0.parquet").read_bytes())
    build_all(fixture_config)
    assert not stale.exists()
