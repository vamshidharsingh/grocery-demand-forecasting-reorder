"""Exploration as a script. Figures go to reports/figures, numbers to reports/tables.

A notebook is fine for poking at the data, but it is not the product: nothing in the
README may depend on a cell someone ran once. Every figure here is reproducible with
`fresh eda`.

The hourly columns are read with list.get(h) rather than exploded. Exploding 4.5M
rows by 24 hours gives 108M rows and needs several GB; 24 column expressions read the
same values in one pass over the file.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from fresh import charts, logs
from fresh.classify import classify
from fresh.config import DataConfig, data_config
from fresh.prepare import scan

log = logs.get("eda")

HOURS = range(24)


def _figures_dir(config: DataConfig) -> Path:
    path = config.paths.reports / "figures"
    path.mkdir(parents=True, exist_ok=True)
    return path


def hourly_summary(frame: pl.LazyFrame, config: DataConfig) -> pl.DataFrame:
    """Out-of-stock rate and mean sales per hour of day, over every row."""
    exprs = []
    for hour in HOURS:
        exprs.append(pl.col("hours_stock_status").list.get(hour).mean().alias(f"oos_{hour}"))
        exprs.append(pl.col("hours_sale").list.get(hour).mean().alias(f"sale_{hour}"))
    row = frame.select(exprs).collect().row(0, named=True)
    return pl.DataFrame(
        {
            "hour": list(HOURS),
            "oos_rate": [row[f"oos_{h}"] for h in HOURS],
            "mean_sale": [row[f"sale_{h}"] for h in HOURS],
            "in_trading_window": [h in config.trading_hour_range for h in HOURS],
        }
    )


def intraday_profile(frame: pl.LazyFrame) -> pl.DataFrame:
    """Share of the day's sales falling in each hour, on fully in-stock days only.

    Restricted to clean days because a stockout day's shape is the thing being
    measured against, not part of the reference. Days with no sales are dropped: a
    zero day has no shape to contribute.
    """
    clean = frame.filter(pl.col("is_clean_day") & (pl.col("sale_amount") > 0))
    exprs = [
        (pl.col("hours_sale").list.get(hour) / pl.col("sale_amount")).mean().alias(f"s_{hour}")
        for hour in HOURS
    ]
    row = clean.select(exprs).collect().row(0, named=True)
    shares = [row[f"s_{h}"] for h in HOURS]
    return pl.DataFrame({"hour": list(HOURS), "sales_share": shares})


def sales_by_stockout_hours(frame: pl.LazyFrame) -> pl.DataFrame:
    """Mean daily sales against how many trading hours were out of stock.

    This is the censoring signature, and the reason the project exists. Sales fall as
    out-of-stock hours rise. Some of that fall is real (a slow day gets restocked
    late) but most of it is the shelf being empty while shoppers still wanted the
    product, and a model trained on this column learns to want less stock.
    """
    return (
        frame.group_by("oos_hours_trading")
        .agg(
            pl.len().alias("days"),
            pl.col("sale_amount").mean().alias("mean_sale"),
            pl.col("sale_amount").median().alias("median_sale"),
            pl.col("sale_amount_trading").mean().alias("mean_sale_trading"),
        )
        .sort("oos_hours_trading")
        .collect()
    )


def stockout_by_category(frame: pl.LazyFrame, config: DataConfig) -> pl.DataFrame:
    t_count = config.trading_hours_count
    return (
        frame.group_by("first_category_id")
        .agg(
            pl.len().alias("days"),
            pl.col("series_id").n_unique().alias("series"),
            pl.col("is_stockout_day").mean().alias("stockout_day_rate"),
            (pl.col("oos_hours_trading").sum() / (pl.len() * t_count)).alias("oos_hour_rate"),
            pl.col("sale_amount").mean().alias("mean_sale"),
        )
        .sort("oos_hour_rate", descending=True)
        .collect()
    )


def _plot_stockout_by_hour(summary: pl.DataFrame, config: DataConfig, out: Path) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    hours = summary["hour"].to_list()
    rates = [r * 100 for r in summary["oos_rate"].to_list()]
    start, end = config.trading_hours

    ax.axvspan(
        start - 0.5,
        end - 0.5,
        color=charts.SURFACE,
        zorder=0,
        label=f"Hours the dataset annotates ({start}:00-{end - 1}:00)",
    )
    ax.plot(
        hours,
        rates,
        color=charts.ACCENT,
        linewidth=2.4,
        marker="o",
        markersize=4,
        label="Out of stock",
    )
    peak = int(np.argmax(rates))
    trough = int(np.argmin(rates[start:end]) + start)
    for hour, colour, label, dy in (
        (peak, charts.BAD, "worst", 14),
        (trough, charts.GOOD, "best", -24),
    ):
        ax.annotate(
            f"{hour}:00, {rates[hour]:.0f}% {label}",
            xy=(hour, rates[hour]),
            xytext=(-8 if hour > 18 else 0, dy),
            textcoords="offset points",
            ha="right" if hour > 18 else "center",
            fontsize=9,
            color=colour,
        )
    ax.set_xticks(list(range(0, 24, 2)))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)])
    ax.set_ylim(0, max(rates) * 1.38)
    ax.legend(loc="upper left", ncol=1)
    charts.titled(
        ax,
        "Shelves empty as the day goes on, so the afternoon is where demand is hidden",
        "Hour of day (store local time)",
        "Share of store-product-days\nout of stock (%)",
        note=(
            f"Every store-product-day in the 90-day training split. Out of stock is lowest at "
            f"{trough}:00 ({rates[trough]:.0f}%) and highest at {peak}:00 ({rates[peak]:.0f}%). "
            "Sales recorded in those late hours are a floor on demand, not demand itself."
        ),
    )
    return charts.save(fig, out / "stockout_rate_by_hour.png")


def _plot_intraday_profile(profile: pl.DataFrame, config: DataConfig, out: Path) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    hours = profile["hour"].to_list()
    shares = [s * 100 for s in profile["sales_share"].to_list()]
    start, end = config.trading_hours
    inside = sum(shares[start:end])

    colours = [charts.ACCENT if h in config.trading_hour_range else charts.MUTED for h in hours]
    ax.bar(hours, shares, color=colours, width=0.78)
    ax.set_xticks(list(range(0, 24, 2)))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)])
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=charts.ACCENT),
        plt.Rectangle((0, 0), 1, 1, color=charts.MUTED),
    ]
    ax.legend(
        handles,
        [f"Annotated hours ({start}:00-{end - 1}:00)", "Hours with no stock annotation"],
        loc="upper right",
    )
    charts.titled(
        ax,
        "Sales run in two waves, a morning peak and a late-afternoon peak",
        "Hour of day (store local time)",
        "Share of the day's sales (%)",
        note=(
            f"Fully in-stock days only, so this is the shape of an unconstrained day. "
            f"{inside:.1f}% of a day's sales fall inside the annotated window and {100 - inside:.1f}% "
            "outside it, which is why demand recovery reads all 24 hours of stock status."
        ),
    )
    return charts.save(fig, out / "intraday_sales_profile.png")


def _plot_sales_vs_stockout(table: pl.DataFrame, config: DataConfig, out: Path) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    hours = table["oos_hours_trading"].to_list()
    mean = table["mean_sale"].to_list()
    days = table["days"].to_list()
    clean = mean[0]
    peak_idx = int(np.argmax(mean))
    lift = mean[peak_idx] / clean - 1
    drop = 1 - mean[-1] / clean

    colours = [charts.ACCENT if m >= clean else charts.BAD for m in mean]
    bars = ax.bar(hours, mean, color=colours, width=0.78)
    for bar, n in zip(bars, days, strict=True):
        label = f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"
        ax.annotate(
            label,
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=7.5,
            color=charts.MUTED,
        )
    ax.axhline(clean, color=charts.INK, linestyle="--", linewidth=1.5, zorder=5)
    ax.set_xticks(hours)
    ax.set_ylim(0, max(mean) * 1.38)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=charts.ACCENT),
        plt.Rectangle((0, 0), 1, 1, color=charts.BAD),
        plt.Line2D([0], [0], color=charts.INK, linestyle="--", linewidth=1.5),
    ]
    ax.legend(
        handles,
        [
            "Sells more than a fully stocked day",
            "Sells less",
            f"Fully in stock: {clean:.2f} units/day",
        ],
        loc="upper right",
        ncol=1,
    )
    ax.annotate(
        f"+{lift * 100:.0f}% against a fully stocked day",
        xy=(hours[peak_idx], mean[peak_idx]),
        xytext=(18, 44),
        textcoords="offset points",
        ha="left",
        fontsize=9,
        color=charts.ACCENT,
        arrowprops={
            "arrowstyle": "->",
            "color": charts.ACCENT,
            "linewidth": 1.1,
            "connectionstyle": "angle3,angleA=0,angleB=90",
        },
    )
    charts.titled(
        ax,
        f"Stockouts strike the busiest days: sales run {lift * 100:.0f}% above normal "
        "right up until the shelf is empty",
        f"Trading hours out of stock (of {config.trading_hours_count})",
        "Mean recorded sales\n(normalized units per day)",
        note=(
            f"Training split, grouped by how much of the day was out of stock. Days that lose 1 to "
            f"{max(h for h, m in zip(hours, mean, strict=True) if m >= clean)} hours of stock still "
            f"record more than a fully stocked day, peaking {lift * 100:.0f}% above it: a shelf "
            f"empties because demand was high, not low. Only when stock is gone for most of the day "
            f"does the recorded number collapse, to {drop * 100:.0f}% below a clean day. Both halves "
            "are censoring. The left half hides demand on exactly the days worth forecasting well, "
            "and a model trained on this column reads the whole shape as what shoppers wanted."
        ),
    )
    return charts.save(fig, out / "sales_drop_on_stockout_days.png")


# A category holding a handful of series can top any rate ranking on noise alone.
MIN_SERIES_FOR_CATEGORY_RANKING = 50


def _plot_stockout_by_category(table: pl.DataFrame, out: Path, top: int = 15) -> Path:
    import matplotlib.pyplot as plt

    eligible = table.filter(pl.col("series") >= MIN_SERIES_FOR_CATEGORY_RANKING)
    dropped = table.height - eligible.height
    shown = eligible.head(top)
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    labels = [f"Category {c}" for c in shown["first_category_id"].to_list()]
    rates = [r * 100 for r in shown["oos_hour_rate"].to_list()]
    positions = range(len(labels))
    ax.barh(list(positions), rates, color=charts.ACCENT, height=0.72)
    ax.set_yticks(list(positions))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for pos, rate, series in zip(positions, rates, shown["series"].to_list(), strict=True):
        ax.annotate(
            f"{rate:.1f}%  ({series:,} series)",
            xy=(rate, pos),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=charts.MUTED,
        )
    ax.set_xlim(0, max(rates) * 1.32)
    # Weighted by days, so a category with few series does not count as much as one
    # with thousands.
    overall: float = table.select(
        (pl.col("oos_hour_rate") * pl.col("days")).sum() / pl.col("days").sum()
    ).item()
    charts.titled(
        ax,
        f"The worst category runs empty {rates[0]:.0f}% of trading hours, "
        f"against {overall * 100:.0f}% across all of them",
        "Share of trading hours out of stock (%)",
        "First-level product category",
        note=(
            f"Top {len(labels)} of {eligible.height} first-level categories in the training split, "
            f"ranked by out-of-stock hours. {dropped} categories holding fewer than "
            f"{MIN_SERIES_FOR_CATEGORY_RANKING} series are left out, because a rate over a handful "
            "of series moves on noise. The dataset publishes category ids, not names, so these "
            "cannot be labelled with the goods they hold."
        ),
    )
    return charts.save(fig, out / "stockout_rate_by_category.png")


def _plot_demand_classes(classified: pl.DataFrame, config: DataConfig, out: Path) -> Path:
    import matplotlib.pyplot as plt

    cuts = config.demand_classes
    frame = classified.filter(pl.col("adi").is_not_null() & pl.col("cv2").is_not_null())
    sample = frame.sample(n=min(12000, frame.height), seed=7)

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    counts = dict(frame.group_by("demand_class").agg(pl.len().alias("n")).iter_rows())
    palette = {
        "smooth": charts.ACCENT,
        "erratic": charts.WARN,
        "intermittent": "#1d4ed8",
        "lumpy": charts.BAD,
        "too_sparse": charts.MUTED,
    }
    for name, colour in palette.items():
        part = sample.filter(pl.col("demand_class") == name)
        if part.is_empty():
            continue
        total = counts.get(name, 0)
        ax.scatter(
            part["adi"],
            part["cv2"],
            s=7,
            alpha=0.35,
            color=colour,
            linewidths=0,
            label=f"{name.replace('_', ' ')}  {total:,} series "
            f"({total / frame.height * 100:.1f}%)",
        )
    ax.axvline(cuts.adi_cut, color=charts.INK, linewidth=1.1, linestyle="--")
    ax.axhline(cuts.cv2_cut, color=charts.INK, linewidth=1.1, linestyle="--")
    ax.annotate(
        f"ADI {cuts.adi_cut}",
        xy=(cuts.adi_cut, ax.get_ylim()[1]),
        xytext=(4, -12),
        textcoords="offset points",
        fontsize=8.5,
        color=charts.INK,
    )
    ax.annotate(
        f"CV² {cuts.cv2_cut}",
        xy=(ax.get_xlim()[1], cuts.cv2_cut),
        xytext=(-52, 4),
        textcoords="offset points",
        fontsize=8.5,
        color=charts.INK,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis, ticks in (
        (ax.xaxis, [1.0, 1.2, 1.5, 2.0, 2.5, 3.0]),
        (ax.yaxis, [0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]),
    ):
        axis.set_major_locator(plt.FixedLocator(ticks))
        axis.set_minor_locator(plt.NullLocator())
        axis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.legend(
        loc="lower right",
        markerscale=2.6,
        handletextpad=0.3,
        title="Demand class",
        title_fontsize=9,
    )
    smooth_share = counts.get("smooth", 0) / frame.height * 100
    charts.titled(
        ax,
        f"{smooth_share:.0f}% of series are smooth demand, so intermittent-demand methods "
        "apply to a small corner",
        "Average demand interval, days between days with any sale (log scale)",
        "Squared coefficient of variation\nof non-zero demand (log scale)",
        note=(
            f"Each point is one of {frame.height:,} store-product series, classified on raw sales "
            f"over the 90 training days by the Syntetos-Boylan rule. A sample of {sample.height:,} "
            "points is drawn to keep the figure readable. Raw sales are censored by stockouts, so "
            "these classes are recomputed on recovered demand in the next phase."
        ),
    )
    return charts.save(fig, out / "demand_classes.png")


def run(split: str = "train", config: DataConfig | None = None) -> dict[str, Path]:
    config = config or data_config()
    charts.apply_style()
    frame = scan(split, config)
    out = _figures_dir(config)
    tables = config.paths.reports / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    hourly = hourly_summary(frame, config)
    profile = intraday_profile(frame)
    by_stockout = sales_by_stockout_hours(frame)
    by_category = stockout_by_category(frame, config)
    classified = classify(frame, "sale_amount", config)

    hourly.write_csv(tables / f"hourly_summary_{split}.csv")
    profile.write_csv(tables / f"intraday_profile_{split}.csv")
    by_stockout.write_csv(tables / f"sales_by_stockout_hours_{split}.csv")
    by_category.write_csv(tables / f"stockout_by_category_{split}.csv")

    made = {
        "stockout_by_hour": _plot_stockout_by_hour(hourly, config, out),
        "intraday_profile": _plot_intraday_profile(profile, config, out),
        "sales_vs_stockout": _plot_sales_vs_stockout(by_stockout, config, out),
        "stockout_by_category": _plot_stockout_by_category(by_category, out),
        "demand_classes": _plot_demand_classes(classified, config, out),
    }

    clean = by_stockout["mean_sale"][0]
    worst = by_stockout["mean_sale"][-1]
    facts = {
        "split": split,
        "rows": frame.select(pl.len()).collect().item(),
        "series": classified.height,
        "stockout_day_rate": frame.select(pl.col("is_stockout_day").mean()).collect().item(),
        "oos_hour_rate_trading": float(
            np.mean([hourly["oos_rate"][h] for h in config.trading_hour_range])
        ),
        "sales_share_in_trading_window": float(
            sum(profile["sales_share"][h] for h in config.trading_hour_range)
        ),
        "mean_sale_clean_day": clean,
        "mean_sale_fully_out_of_stock_day": worst,
        "recorded_sales_drop_fully_out_of_stock": 1 - worst / clean,
        "demand_class_shares": {
            row["demand_class"]: row["n"] / classified.height
            for row in classified.group_by("demand_class")
            .agg(pl.len().alias("n"))
            .iter_rows(named=True)
        },
        "series_with_no_clean_day": frame.group_by("series_id")
        .agg(pl.col("is_clean_day").sum().alias("clean"))
        .filter(pl.col("clean") == 0)
        .select(pl.len())
        .collect()
        .item(),
    }
    (tables / f"eda_facts_{split}.json").write_text(json.dumps(facts, indent=2, default=str))
    log.info(
        "eda complete",
        split=split,
        figures=len(made),
        out=str(out.relative_to(config.paths.reports.parent)),
    )
    return made
