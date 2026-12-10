"""The data contract.

Two layers, because one tool does not fit both jobs:

* pandera owns the column contract: dtype, range, nullability. Declarative and
  readable, and its failure cases name the offending column and row.
* polars owns the structural rules: that the hourly arrays are 24 long, that the
  out-of-stock count agrees with the hourly status, that the hourly sales sum to the
  daily total, that no store-product-day repeats and no series has a gap in its dates.
  These are cross-column and cross-row, which pandera expresses badly.

Both run on the raw files, before any derived column exists. A failure is loud: the
checks that would invalidate every downstream number raise, and the softer ones are
counted and reported.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandera.polars as pa
import polars as pl

from fresh import logs
from fresh.config import DataConfig, data_config
from fresh.data import scan_raw

log = logs.get("schema")

HOURS_PER_DAY = 24


def raw_schema(config: DataConfig | None = None) -> pa.DataFrameSchema:
    config = config or data_config()
    t_count = config.trading_hours_count
    ids = (
        "city_id",
        "store_id",
        "management_group_id",
        "first_category_id",
        "second_category_id",
        "third_category_id",
        "product_id",
    )
    columns: dict[str, pa.Column] = {
        name: pa.Column(pl.Int64, pa.Check.ge(0), nullable=False) for name in ids
    }
    columns |= {
        "dt": pa.Column(pl.String, pa.Check.str_matches(r"^\d{4}-\d{2}-\d{2}$"), nullable=False),
        "sale_amount": pa.Column(pl.Float64, pa.Check.ge(0), nullable=False),
        "hours_sale": pa.Column(pl.List(pl.Float64), nullable=False),
        "hours_stock_status": pa.Column(pl.List(pl.Int64), nullable=False),
        "stock_hour6_22_cnt": pa.Column(pl.Int32, pa.Check.between(0, t_count), nullable=False),
        # A discount is a multiplier on price: 1.0 is full price, 0.9 is 10% off.
        # The upper bound is above 1.0 because 34 train rows carry a small price rise.
        "discount": pa.Column(pl.Float64, pa.Check.between(0.0, 1.5), nullable=False),
        "holiday_flag": pa.Column(pl.Int32, pa.Check.isin([0, 1]), nullable=False),
        "activity_flag": pa.Column(pl.Int32, pa.Check.isin([0, 1]), nullable=False),
        "precpt": pa.Column(pl.Float64, pa.Check.ge(0), nullable=False),
        "avg_temperature": pa.Column(pl.Float64, pa.Check.between(-50, 60), nullable=False),
        "avg_humidity": pa.Column(pl.Float64, pa.Check.between(0, 100), nullable=False),
        "avg_wind_level": pa.Column(pl.Float64, pa.Check.ge(0), nullable=False),
    }
    return pa.DataFrameSchema(columns, strict=False, coerce=False, name="FreshRetailNet raw")


@dataclass
class Check:
    name: str
    description: str
    failures: int
    rows_checked: int
    fatal: bool
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.failures == 0


@dataclass
class ValidationReport:
    split: str
    rows: int
    series: int
    checks: list[Check]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    @property
    def fatal_failures(self) -> list[Check]:
        return [c for c in self.checks if c.fatal and not c.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "rows": self.rows,
            "series": self.series,
            "passed": self.passed,
            "checks": [asdict(c) for c in self.checks],
        }


def _structural_checks(frame: pl.LazyFrame, config: DataConfig) -> list[Check]:
    t_start, t_end = config.trading_hours
    rows = frame.select(pl.len()).collect().item()

    counts = (
        frame.select(
            (pl.col("hours_sale").list.len() != HOURS_PER_DAY).sum().alias("sale_len"),
            (pl.col("hours_stock_status").list.len() != HOURS_PER_DAY).sum().alias("status_len"),
            pl.col("hours_stock_status")
            .list.eval((pl.element() != 0) & (pl.element() != 1))
            .list.sum()
            .sum()
            .alias("status_values"),
            (pl.col("hours_sale").list.min() < 0).sum().alias("negative_hourly_sale"),
            (
                pl.col("hours_stock_status").list.slice(t_start, t_end - t_start).list.sum()
                != pl.col("stock_hour6_22_cnt")
            )
            .sum()
            .alias("oos_count_mismatch"),
            ((pl.col("hours_sale").list.sum() - pl.col("sale_amount")).abs() > 1e-6)
            .sum()
            .alias("hourly_sum_mismatch"),
        )
        .collect()
        .row(0, named=True)
    )

    checks = [
        Check(
            "hours_sale length",
            f"hours_sale holds exactly {HOURS_PER_DAY} values",
            counts["sale_len"],
            rows,
            fatal=True,
        ),
        Check(
            "hours_stock_status length",
            f"hours_stock_status holds exactly {HOURS_PER_DAY} values",
            counts["status_len"],
            rows,
            fatal=True,
        ),
        Check(
            "stock status domain",
            "every hourly stock status is 0 or 1",
            counts["status_values"],
            rows,
            fatal=True,
        ),
        Check(
            "hourly sales non-negative",
            "no hour records negative sales",
            counts["negative_hourly_sale"],
            rows,
            fatal=True,
        ),
        Check(
            "out-of-stock count agrees",
            f"stock_hour6_22_cnt equals the out-of-stock hours in [{t_start}, {t_end})",
            counts["oos_count_mismatch"],
            rows,
            fatal=True,
            detail={"window": [t_start, t_end], "one_means": "out_of_stock"},
        ),
        Check(
            "hourly sales sum to daily",
            "sum(hours_sale) equals sale_amount within 1e-6",
            counts["hourly_sum_mismatch"],
            rows,
            fatal=True,
        ),
    ]

    key = config.series_key
    dupes = (
        frame.group_by([*key, "dt"])
        .len()
        .filter(pl.col("len") > 1)
        .select(pl.len())
        .collect()
        .item()
    )
    checks.append(
        Check(
            "no duplicate store-product-day",
            "each series has at most one row per date",
            dupes,
            rows,
            fatal=True,
        )
    )

    # A gap means a series is missing a date that other series have. Every series in
    # this dataset is meant to cover the same contiguous window.
    per_series = (
        frame.group_by(key)
        .agg(
            pl.col("dt").n_unique().alias("days"),
            pl.col("dt").min().alias("first"),
            pl.col("dt").max().alias("last"),
        )
        .collect()
    )
    expected_days = frame.select(pl.col("dt").n_unique()).collect().item()
    ragged = int((per_series["days"] != expected_days).sum())
    checks.append(
        Check(
            "no gaps in series dates",
            f"every series covers all {expected_days} dates in the split",
            ragged,
            per_series.height,
            fatal=True,
            detail={
                "expected_days": expected_days,
                "first": per_series["first"].min(),
                "last": per_series["last"].max(),
            },
        )
    )

    # Soft checks: real but survivable. Counted, reported, never raised.
    soft = (
        frame.select(
            (pl.col("discount") > 1.0).sum().alias("price_increase"),
            (pl.col("discount") <= config.discount_missing_sentinel).sum().alias("discount_zero"),
        )
        .collect()
        .row(0, named=True)
    )
    # Read hour by hour with list.get rather than exploding both arrays together.
    # Exploding couples their lengths, and a file whose arrays are ragged would abort
    # the whole run here instead of being reported by the length check above.
    contradiction = pl.sum_horizontal(
        [
            (
                (pl.col("hours_stock_status").list.get(hour, null_on_oob=True) == 1)
                & (pl.col("hours_sale").list.get(hour, null_on_oob=True) > 0)
            )
            .fill_null(False)
            .cast(pl.UInt32)
            for hour in range(HOURS_PER_DAY)
        ]
    )
    oos_hours = pl.sum_horizontal(
        [
            (pl.col("hours_stock_status").list.get(hour, null_on_oob=True) == 1)
            .fill_null(False)
            .cast(pl.UInt32)
            for hour in range(HOURS_PER_DAY)
        ]
    )
    totals = (
        frame.select(contradiction.sum().alias("with_sales"), oos_hours.sum().alias("oos"))
        .collect()
        .row(0, named=True)
    )
    oos_with_sales, total_oos = totals["with_sales"], totals["oos"]

    checks += [
        Check(
            "discount within [0, 1]",
            "a discount above 1.0 is a price rise, not a discount",
            int(soft["price_increase"]),
            rows,
            fatal=False,
        ),
        Check(
            "discount is not zero",
            "a discount of exactly 0.0 would be a price of zero, read as missing",
            int(soft["discount_zero"]),
            rows,
            fatal=False,
        ),
        Check(
            "out-of-stock hours record no sales",
            "an hour flagged out of stock that still sold means the shelf emptied "
            "part-way through that hour, so its demand is censored rather than zero",
            int(oos_with_sales),
            int(total_oos),
            fatal=False,
        ),
    ]
    return checks


def validate(
    split: str, config: DataConfig | None = None, strict: bool = True
) -> ValidationReport:
    config = config or data_config()
    frame = scan_raw(split, config)
    schema = raw_schema(config)

    column_checks: list[Check] = []
    rows = frame.select(pl.len()).collect().item()
    try:
        schema.validate(frame.collect(), lazy=True)
        column_checks.append(
            Check(
                "column contract",
                "dtypes, ranges and nullability as declared",
                0,
                rows,
                fatal=True,
                detail={"columns": len(schema.columns)},
            )
        )
    except pa.errors.SchemaErrors as error:
        cases = error.failure_cases
        column_checks.append(
            Check(
                "column contract",
                "dtypes, ranges and nullability as declared",
                cases.height,
                rows,
                fatal=True,
                detail={"failures": cases.head(20).to_dicts()},
            )
        )

    series = frame.select(pl.struct(config.series_key).n_unique()).collect().item()
    report = ValidationReport(
        split=split,
        rows=rows,
        series=series,
        checks=column_checks + _structural_checks(frame, config),
    )

    for check in report.checks:
        level = log.info if check.passed else (log.error if check.fatal else log.warning)
        level(
            "check",
            split=split,
            name=check.name,
            failures=check.failures,
            of=check.rows_checked,
            fatal=check.fatal,
        )

    if strict and report.fatal_failures:
        names = ", ".join(c.name for c in report.fatal_failures)
        raise ValueError(
            f"{split}: data contract broken on [{names}]. See the report in reports/."
        )
    return report


def write_report(reports: list[ValidationReport], config: DataConfig | None = None) -> Path:
    config = config or data_config()
    out_dir = config.paths.reports / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {"splits": [r.to_dict() for r in reports]}
    (out_dir / "data_validation.json").write_text(json.dumps(payload, indent=2, default=str))

    lines = [
        "# Data validation",
        "",
        "Generated by `fresh data validate`. Every number here comes from a run.",
        "",
    ]
    for report in reports:
        lines += [
            f"## {report.split}",
            "",
            f"{report.rows:,} rows, {report.series:,} store-product series. "
            f"Contract {'holds' if report.passed else 'BROKEN'}.",
            "",
            "| Check | Rule | Failures | Of | Severity |",
            "|---|---|---|---|---|",
        ]
        for check in report.checks:
            severity = "fatal" if check.fatal else "advisory"
            lines.append(
                f"| {check.name} | {check.description} | {check.failures:,} "
                f"| {check.rows_checked:,} | {severity} |"
            )
        lines.append("")
    path = out_dir / "data_validation.md"
    path.write_text("\n".join(lines))
    log.info("validation report written", path=str(path.name), splits=len(reports))
    return path
