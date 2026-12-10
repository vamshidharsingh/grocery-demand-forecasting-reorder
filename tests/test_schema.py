"""The contract has to fail on broken data, not just pass on good data.

Each test breaks exactly one rule and asserts that the matching check catches it.
A contract that only ever gets shown valid data is not a contract.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from fresh.config import DataConfig
from fresh.schema import ValidationReport, validate, write_report


def _check(report: ValidationReport, name: str):
    found = [c for c in report.checks if c.name == name]
    assert found, f"no check named {name!r} in {[c.name for c in report.checks]}"
    return found[0]


def _corrupt(config: DataConfig, split: str, transform) -> None:
    path = config.paths.raw / f"{split}.parquet"
    transform(pl.read_parquet(path)).write_parquet(path)


def test_clean_fixture_passes_every_fatal_check(fixture_config: DataConfig) -> None:
    report = validate("train", fixture_config)
    assert report.fatal_failures == []
    assert report.rows == 6 * 14
    assert report.series == 6


def test_report_is_written_for_both_splits(fixture_config: DataConfig, tmp_path: Path) -> None:
    reports = [validate(s, fixture_config) for s in ("train", "eval")]
    path = write_report(reports, fixture_config)
    text = path.read_text()
    assert path.exists() and (path.parent / "data_validation.json").exists()
    assert "## train" in text and "## eval" in text


def test_short_hourly_array_is_caught(fixture_config: DataConfig) -> None:
    _corrupt(
        fixture_config,
        "train",
        lambda df: df.with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(pl.col("hours_sale").list.slice(0, 12))
            .otherwise(pl.col("hours_sale"))
            .alias("hours_sale")
        ),
    )
    report = validate("train", fixture_config, strict=False)
    assert _check(report, "hours_sale length").failures == 1


def test_stock_status_outside_zero_one_is_caught(fixture_config: DataConfig) -> None:
    # Shifting by 2 guarantees a value outside {0, 1}. Shifting a clean all-zero row
    # by 1 would only turn it into an all-out-of-stock row, which is still valid.
    _corrupt(
        fixture_config,
        "train",
        lambda df: df.with_columns(
            pl.when(pl.int_range(pl.len()) == 2)
            .then(pl.col("hours_stock_status").list.eval(pl.element() + 2))
            .otherwise(pl.col("hours_stock_status"))
            .alias("hours_stock_status")
        ),
    )
    report = validate("train", fixture_config, strict=False)
    assert _check(report, "stock status domain").failures == 24


def test_out_of_stock_count_disagreeing_with_the_array_is_caught(
    fixture_config: DataConfig,
) -> None:
    _corrupt(
        fixture_config,
        "train",
        lambda df: df.with_columns(
            pl.when(pl.int_range(pl.len()) < 3)
            .then(pl.col("stock_hour6_22_cnt") + 1)
            .otherwise(pl.col("stock_hour6_22_cnt"))
            .alias("stock_hour6_22_cnt")
        ),
    )
    report = validate("train", fixture_config, strict=False)
    assert _check(report, "out-of-stock count agrees").failures == 3


def test_counting_hour_22_instead_of_stopping_at_21_is_caught(
    fixture_config: DataConfig,
) -> None:
    """The window is [6, 22), not [6, 22]. A fixture row that is out of stock at 22:00
    must not change the count, so counting it is a contract failure."""

    def transform(df: pl.DataFrame) -> pl.DataFrame:
        status = df["hours_stock_status"].to_list()
        status[0] = status[0][:22] + [1, 0]
        return df.with_columns(
            pl.Series("hours_stock_status", status, dtype=pl.List(pl.Int64)),
            pl.when(pl.int_range(pl.len()) == 0)
            .then(pl.col("stock_hour6_22_cnt") + 1)
            .otherwise(pl.col("stock_hour6_22_cnt"))
            .alias("stock_hour6_22_cnt"),
        )

    _corrupt(fixture_config, "train", transform)
    report = validate("train", fixture_config, strict=False)
    assert _check(report, "out-of-stock count agrees").failures == 1


def test_hourly_sales_not_summing_to_the_daily_total_is_caught(
    fixture_config: DataConfig,
) -> None:
    _corrupt(
        fixture_config,
        "train",
        lambda df: df.with_columns(
            pl.when(pl.int_range(pl.len()) < 2)
            .then(pl.col("sale_amount") + 0.5)
            .otherwise(pl.col("sale_amount"))
            .alias("sale_amount")
        ),
    )
    report = validate("train", fixture_config, strict=False)
    assert _check(report, "hourly sales sum to daily").failures == 2


def test_duplicate_store_product_day_is_caught(fixture_config: DataConfig) -> None:
    _corrupt(fixture_config, "train", lambda df: pl.concat([df, df.head(1)]))
    report = validate("train", fixture_config, strict=False)
    assert _check(report, "no duplicate store-product-day").failures == 1


def test_a_gap_in_a_series_is_caught(fixture_config: DataConfig) -> None:
    _corrupt(
        fixture_config,
        "train",
        lambda df: df.filter(
            ~(
                (pl.col("store_id") == 0)
                & (pl.col("product_id") == 0)
                & (pl.col("dt") == "2024-04-05")
            )
        ),
    )
    report = validate("train", fixture_config, strict=False)
    assert _check(report, "no gaps in series dates").failures == 1


def test_negative_hourly_sales_are_caught(fixture_config: DataConfig) -> None:
    def transform(df: pl.DataFrame) -> pl.DataFrame:
        sales = df["hours_sale"].to_list()
        sales[0] = [-1.0] + sales[0][1:]
        return df.with_columns(pl.Series("hours_sale", sales, dtype=pl.List(pl.Float64)))

    _corrupt(fixture_config, "train", transform)
    report = validate("train", fixture_config, strict=False)
    assert _check(report, "hourly sales non-negative").failures == 1


def test_out_of_range_discount_breaks_the_column_contract(fixture_config: DataConfig) -> None:
    _corrupt(
        fixture_config,
        "train",
        lambda df: df.with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(9.0)
            .otherwise(pl.col("discount"))
            .alias("discount")
        ),
    )
    report = validate("train", fixture_config, strict=False)
    assert _check(report, "column contract").failures > 0


def test_strict_mode_raises_on_a_fatal_failure(fixture_config: DataConfig) -> None:
    _corrupt(fixture_config, "train", lambda df: pl.concat([df, df.head(1)]))
    with pytest.raises(ValueError, match="data contract broken"):
        validate("train", fixture_config, strict=True)


def test_advisory_failures_do_not_raise(fixture_config: DataConfig) -> None:
    """A discount of exactly zero is wrong but survivable: it is read as missing."""
    _corrupt(
        fixture_config,
        "train",
        lambda df: df.with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(0.0)
            .otherwise(pl.col("discount"))
            .alias("discount")
        ),
    )
    report = validate("train", fixture_config, strict=True)
    assert _check(report, "discount is not zero").failures == 1
    assert report.fatal_failures == []
