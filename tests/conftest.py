"""A tiny synthetic dataset shaped exactly like FreshRetailNet-50K.

CI cannot download 115 MB of parquet on every push, and a test that needs the real
file is a test nobody runs. The fixture reproduces the structure the contract cares
about: 24-hour arrays, 1 meaning out of stock, and an out-of-stock count that covers
hours 6 to 21 only. Its numbers are made up; its shape is not.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest

from fresh.config import (
    DataConfig,
    DemandClassConfig,
    PathsConfig,
    RecoveryConfig,
    SourceConfig,
)

HOURS = 24
TRADING = range(6, 22)

# A plausible intraday shape: quiet overnight, morning peak, second peak late afternoon.
BASE_PROFILE = [
    0.008,
    0.005,
    0.003,
    0.002,
    0.002,
    0.009,
    0.026,
    0.049,
    0.076,
    0.088,
    0.084,
    0.064,
    0.051,
    0.049,
    0.058,
    0.077,
    0.088,
    0.070,
    0.050,
    0.043,
    0.034,
    0.024,
    0.015,
    0.009,
]


def make_day(
    daily_total: float,
    out_of_stock_hours: tuple[int, ...] = (),
    profile: list[float] | None = None,
) -> dict[str, object]:
    """One row's hourly arrays. Sales in out-of-stock hours are set to zero and the
    daily total is the sum of what is left, which is how censoring shows up in the
    real file."""
    profile = profile or BASE_PROFILE
    status = [1 if hour in out_of_stock_hours else 0 for hour in range(HOURS)]
    sale = [
        0.0 if status[hour] else round(daily_total * profile[hour], 6) for hour in range(HOURS)
    ]
    return {
        "hours_sale": sale,
        "hours_stock_status": status,
        "sale_amount": round(sum(sale), 6),
        "stock_hour6_22_cnt": sum(status[h] for h in TRADING),
    }


def build_raw(
    path: Path,
    series: int = 6,
    days: int = 14,
    start: date = date(2024, 4, 1),
    stockout_every: int = 4,
) -> pl.DataFrame:
    rows = []
    for index in range(series):
        store, product = index % 3, index // 3
        for offset in range(days):
            day = start + timedelta(days=offset)
            # A deterministic weekly bump, so the fixture has a weekday pattern to find.
            total = 2.0 + 0.5 * (day.weekday() >= 5) + 0.1 * (index % 4)
            oos: tuple[int, ...] = ()
            if stockout_every and offset % stockout_every == stockout_every - 1:
                oos = tuple(range(17, 22))
            hourly = make_day(total, oos)
            rows.append(
                {
                    "city_id": index % 2,
                    "store_id": store,
                    "management_group_id": 0,
                    "first_category_id": index % 2,
                    "second_category_id": index % 3,
                    "third_category_id": index,
                    "product_id": product,
                    "dt": day.isoformat(),
                    "discount": 1.0 if offset % 3 else 0.9,
                    "holiday_flag": int(day.weekday() >= 5),
                    "activity_flag": offset % 5 == 0,
                    "precpt": 0.5 * offset,
                    "avg_temperature": 18.0 + offset * 0.1,
                    "avg_humidity": 60.0,
                    "avg_wind_level": 1.5,
                    **hourly,
                }
            )
    frame = (
        pl.DataFrame(rows)
        .with_columns(
            pl.col("stock_hour6_22_cnt").cast(pl.Int32),
            pl.col("holiday_flag").cast(pl.Int32),
            pl.col("activity_flag").cast(pl.Int32),
            pl.col("hours_stock_status").cast(pl.List(pl.Int64)),
        )
        .select(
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
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)
    return frame


@pytest.fixture
def fixture_config(tmp_path: Path) -> DataConfig:
    raw, parquet, reports = tmp_path / "raw", tmp_path / "parquet", tmp_path / "reports"
    build_raw(raw / "train.parquet", days=14)
    build_raw(raw / "eval.parquet", days=7, start=date(2024, 4, 15))
    return DataConfig(
        source=SourceConfig(
            hf_repo="fixture/none",
            revision="main",
            license="CC BY 4.0",
            citation="fixture",
            files={"train": "train.parquet", "eval": "eval.parquet"},
        ),
        checksums={},
        paths=PathsConfig(raw=raw, parquet=parquet, reports=reports),
        series_key=["store_id", "product_id"],
        trading_hours=(6, 22),
        recover_hours=(0, 24),
        demand_classes=DemandClassConfig(),
        # The fixture holds 84 rows, not 4.5M, so the Tobit's minimum cell size and
        # the masking test's sample sizes are scaled to it. Everything else is the
        # production default, so the tests exercise the real settings.
        recovery=RecoveryConfig(
            tobit_min_uncensored=5,
            masking_series_per_class=4,
            masking_days_per_series=2,
        ),
    )


@pytest.fixture
def forecast_config(tmp_path: Path) -> DataConfig:
    """A fixture long enough to backtest on, already recovered and classified.

    Phase 3 reaches 28 days back for its features and scores three non-overlapping
    weeks, so the 14-day fixture the earlier phases use is too short to stand at an
    origin at all. 70 training days is the shortest that gives three real folds.
    """
    raw, parquet, reports = tmp_path / "raw", tmp_path / "parquet", tmp_path / "reports"
    build_raw(raw / "train.parquet", days=70)
    build_raw(raw / "eval.parquet", days=7, start=date(2024, 4, 1) + timedelta(days=70))
    config = DataConfig(
        source=SourceConfig(
            hf_repo="fixture/none",
            revision="main",
            license="CC BY 4.0",
            citation="fixture",
            files={"train": "train.parquet", "eval": "eval.parquet"},
        ),
        checksums={},
        paths=PathsConfig(raw=raw, parquet=parquet, reports=reports),
        series_key=["store_id", "product_id"],
        trading_hours=(6, 22),
        recover_hours=(0, 24),
        demand_classes=DemandClassConfig(),
        recovery=RecoveryConfig(
            tobit_min_uncensored=5,
            masking_series_per_class=4,
            masking_days_per_series=2,
        ),
    )

    from fresh.classify import classify
    from fresh.prepare import build_all
    from fresh.recover_report import recover_split, scan_recovered

    build_all(config)
    tables = reports / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for split in config.source.files:
        recover_split(split, "profile", config)
        classify(scan_recovered(split, config), "demand_recovered", config).write_parquet(
            tables / f"demand_classes_recovered_{split}.parquet"
        )
    return config
