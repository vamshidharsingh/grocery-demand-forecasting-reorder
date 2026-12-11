"""The feature table the forecasters read, built so nothing can see its own future.

Every feature is computed at a **forecast origin** from days on or before it, and the
target is the demand some number of days after. Nothing is shifted after the fact and
no feature is derived from the target window, so a row cannot contain information a
forecaster would not have had on the morning it ran.

One row per (series, origin, horizon). Building per origin rather than per day keeps
the table small: 50,000 series at eight origins and seven horizons is 2.8M rows,
against 31.5M for the usual approach of shifting every column seven ways.

The exceptions to "features come from the past" are the three calendar and promotion
columns of the target day itself — weekday, holiday, discount and activity. Those are
known in advance in any real store: a promotion is planned and a public holiday is in
the calendar. The brief lists them as features for that reason.
"""

from __future__ import annotations

from datetime import date as Date
from datetime import timedelta

import polars as pl

from fresh import logs
from fresh.config import DataConfig, data_config
from fresh.prepare import scan
from fresh.recover_report import scan_recovered

log = logs.get("features")

# The longest history any feature reaches back for. An origin needs this many days
# of history behind it before its features are all defined.
HISTORY_DAYS = 28
LAGS = (1, 2, 3, 4, 5, 6, 7, 14, 21, 28)
ROLLING_WINDOWS = (7, 14, 28)
HORIZONS = tuple(range(1, 8))

TARGETS = ("demand_recovered", "sale_recorded")

# Columns of the target day that a store genuinely knows in advance.
KNOWN_AHEAD = ("weekday", "holiday_flag", "activity_flag", "discount_clean", "on_discount")

CLASS_CODES = {"smooth": 0, "erratic": 1, "intermittent": 2, "lumpy": 3, "too_sparse": 4}


def panel(
    splits: tuple[str, ...] = ("train", "eval"),
    config: DataConfig | None = None,
) -> pl.DataFrame:
    """Recovered demand and recorded sales per series-day, with their covariates.

    Both splits are read into one frame on purpose. A forecast made on the last
    training day has to reach into the evaluation week for its targets, and the
    calendar covariates of those days are known in advance.
    """
    config = config or data_config()
    frames = []
    for split in splits:
        covariates = scan(split, config).select(
            "series_id",
            "date",
            "weekday",
            "holiday_flag",
            "activity_flag",
            "discount_clean",
            "on_discount",
            "second_category_id",
        )
        frames.append(
            scan_recovered(split, config)
            .select(
                "series_id",
                "store_id",
                "product_id",
                "city_id",
                "first_category_id",
                "date",
                "demand_recovered",
                "sale_recorded",
                "oos_hours_window",
                "is_censored",
            )
            .join(covariates, on=["series_id", "date"], how="inner")
            .with_columns(pl.lit(split).alias("split"))
        )
    table = pl.concat(frames).sort("series_id", "date").collect()
    log.info(
        "panel built",
        splits=list(splits),
        rows=table.height,
        series=table["series_id"].n_unique(),
        first_day=str(table["date"].min()),
        last_day=str(table["date"].max()),
    )
    return table


def demand_classes(split: str = "train", config: DataConfig | None = None) -> pl.DataFrame:
    """The demand class per series, on recovered demand. Phase 2 wrote this."""
    config = config or data_config()
    path = config.paths.reports / "tables" / f"demand_classes_recovered_{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `fresh recover --split {split}` first.")
    return (
        pl.read_parquet(path)
        .select("series_id", "demand_class")
        .with_columns(
            pl.col("demand_class")
            .replace_strict(CLASS_CODES, default=4)
            .alias("demand_class_code")
        )
    )


def _history_features(history: pl.DataFrame, origin: Date, target: str) -> pl.DataFrame:
    """One row per series: everything knowable about it on the evening of `origin`."""
    value = pl.col(target)
    offset = pl.col("offset")
    aggregations: list[pl.Expr] = [
        pl.len().alias("history_days"),
        pl.first("store_id").alias("store_id"),
        pl.first("city_id").alias("city_id"),
        pl.first("first_category_id").alias("first_category_id"),
        pl.first("second_category_id").alias("second_category_id"),
    ]
    for lag in LAGS:
        aggregations.append(value.filter(offset == lag - 1).first().alias(f"lag_{lag}"))
    for window in ROLLING_WINDOWS:
        inside = offset < window
        aggregations.append(value.filter(inside).mean().alias(f"roll_mean_{window}"))
        aggregations.append(value.filter(inside).std(ddof=1).alias(f"roll_std_{window}"))
    aggregations.append(value.filter(offset < 7).max().alias("roll_max_7"))
    aggregations.append(value.filter(offset < 7).min().alias("roll_min_7"))
    aggregations.append((value.filter(offset < 28) > 0).mean().alias("nonzero_share_28"))
    # Recent censoring. A series whose shelf has been emptying lately has had its
    # recent history recovered rather than observed, which is worth knowing about.
    aggregations.append(
        pl.col("oos_hours_window").filter(offset < 7).mean().alias("oos_hours_mean_7")
    )
    aggregations.append(
        pl.col("oos_hours_window").filter(offset < 28).mean().alias("oos_hours_mean_28")
    )
    aggregations.append(
        pl.col("is_censored").filter(offset < 28).mean().alias("censored_share_28")
    )
    # One mean per weekday, picked by the target day's weekday further down. The
    # weekly cycle is the strongest signal in 90 days of grocery data.
    for weekday in range(1, 8):
        aggregations.append(
            value.filter(pl.col("weekday") == weekday).mean().alias(f"weekday_mean_{weekday}")
        )

    per_series = history.group_by("series_id").agg(aggregations)
    # Hierarchy aggregates, computed on the same history window so they are as
    # time-safe as the series' own features. This is the only target encoding used.
    for level, name in (("store_id", "store"), ("first_category_id", "category")):
        for window in (7, 28):
            per_series = per_series.join(
                history.filter(pl.col("offset") < window)
                .group_by(level)
                .agg(value.mean().alias(f"{name}_mean_{window}")),
                on=level,
                how="left",
            )
    return per_series.with_columns(
        (pl.col("roll_mean_7") / pl.when(pl.col("roll_mean_28") > 0).then("roll_mean_28"))
        .fill_null(1.0)
        .alias("trend_7_over_28"),
        pl.lit(origin).alias("origin"),
    )


def at_origin(
    table: pl.DataFrame,
    origin: Date,
    target: str = "demand_recovered",
    horizons: tuple[int, ...] = HORIZONS,
    classes: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Feature rows for one forecast origin, one per series and horizon.

    Rows whose target day is missing from the panel are dropped rather than filled:
    a horizon that runs off the end of the data is not an observation.
    """
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; expected one of {TARGETS}")
    history = table.filter(
        (pl.col("date") <= origin) & (pl.col("date") > origin - timedelta(days=HISTORY_DAYS))
    ).with_columns((pl.lit(origin) - pl.col("date")).dt.total_days().alias("offset"))
    if history.is_empty():
        raise ValueError(f"no history on or before {origin}")

    features = _history_features(history, origin, target)
    if classes is not None:
        features = features.join(classes, on="series_id", how="left").with_columns(
            pl.col("demand_class_code").fill_null(CLASS_CODES["too_sparse"]),
            pl.col("demand_class").fill_null("too_sparse"),
        )

    wanted = [origin + timedelta(days=h) for h in horizons]
    future = table.filter(pl.col("date").is_in(wanted)).select(
        "series_id",
        "date",
        *KNOWN_AHEAD,
        pl.col(target).alias("y_true"),
        pl.col("demand_recovered").alias("demand_recovered"),
        pl.col("sale_recorded").alias("sale_recorded"),
        "oos_hours_window",
        "is_censored",
        "split",
    )
    rows = features.join(future, on="series_id", how="inner").with_columns(
        (pl.col("date") - pl.col("origin")).dt.total_days().cast(pl.Int32).alias("horizon")
    )
    # The weekday mean that matches the day being forecast, out of the seven.
    pick: pl.Expr = pl.lit(None, dtype=pl.Float64)
    for weekday in range(1, 8):
        pick = (
            pl.when(pl.col("weekday") == weekday)
            .then(pl.col(f"weekday_mean_{weekday}"))
            .otherwise(pick)
        )
    return rows.with_columns(pick.alias("same_weekday_mean")).drop(
        [f"weekday_mean_{w}" for w in range(1, 8)]
    )


def feature_names(frame: pl.DataFrame) -> list[str]:
    """The model's input columns: everything numeric that is not an identifier."""
    excluded = {
        "series_id",
        "store_id",
        "product_id",
        "city_id",
        "date",
        "origin",
        "split",
        "y_true",
        "demand_recovered",
        "sale_recorded",
        "is_censored",
        "demand_class",
        # Censoring on the target day is not knowable when the forecast is made. It
        # is carried through the table only so scoring can split clean days from
        # censored ones.
        "oos_hours_window",
    }
    return [
        name for name, dtype in frame.schema.items() if name not in excluded and dtype.is_numeric()
    ]


def origin_grid(
    first_day: Date,
    last_origin: Date,
    step_days: int = 7,
    history_days: int = HISTORY_DAYS,
    most_recent: int | None = None,
) -> list[Date]:
    """Forecast origins spaced a week apart, latest first then reversed.

    Anchored on the last origin and stepped backwards, so the most recent weeks are
    always included whatever the window length, and every origin has a full history
    behind it. `most_recent` caps how many are kept, newest first.
    """
    earliest = first_day + timedelta(days=history_days - 1)
    origins = []
    current = last_origin
    while current >= earliest:
        origins.append(current)
        current -= timedelta(days=step_days)
        if most_recent is not None and len(origins) >= most_recent:
            break
    return sorted(origins)


def build(
    table: pl.DataFrame,
    origins: list[Date],
    target: str = "demand_recovered",
    classes: pl.DataFrame | None = None,
    horizons: tuple[int, ...] = HORIZONS,
) -> pl.DataFrame:
    """Stack the feature rows for several origins into one training table."""
    parts = [at_origin(table, origin, target, horizons, classes) for origin in origins]
    stacked = pl.concat(parts)
    log.info(
        "features built",
        target=target,
        origins=len(origins),
        rows=stacked.height,
        features=len(feature_names(stacked)),
        first_origin=str(min(origins)),
        last_origin=str(max(origins)),
    )
    return stacked
