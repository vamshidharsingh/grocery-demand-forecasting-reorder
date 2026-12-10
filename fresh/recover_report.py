"""Run demand recovery end to end and write what the README and the ADR quote.

The order matters. The masking test runs first and picks the method; only then is the
chosen method fitted on the whole split. Nothing downstream may choose a method by
looking at the recovered table, because that table has no truth in it to choose by.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from fresh import charts, logs, masking
from fresh.classify import classify
from fresh.config import DataConfig, data_config
from fresh.data import parquet_dir
from fresh.recover import BASELINE_LABEL, DemandRecoverer, FitColumns, Method, as_float

log = logs.get("recover")

TRANSFORM_COLUMNS = (
    *FitColumns,
    "store_id",
    "product_id",
    "city_id",
    "date",
)
CLASS_ORDER = ("smooth", "erratic", "intermittent", "lumpy", "too_sparse")


def recovered_dir(split: str, config: DataConfig) -> Path:
    return config.paths.parquet / "recovered" / split


def _city_chunks(
    split: str, config: DataConfig, columns: tuple[str, ...]
) -> Iterator[pl.DataFrame]:
    """One city at a time. 4.5M rows by 24 hours does not need to be resident at once."""
    files = sorted(parquet_dir(split, config).glob("city_id=*.parquet"))
    if not files:
        raise FileNotFoundError(f"no curated parquet for {split}. Run `fresh data prepare` first.")
    available = set(pl.scan_parquet(files[0]).collect_schema().names())
    wanted = [name for name in columns if name in available]
    for path in files:
        yield pl.read_parquet(path, columns=wanted)


def fit_split(config: DataConfig) -> str:
    """The split a recoverer learns from: the first one listed, which is train.

    An intraday shape is a property of the series, so it is learned from history and
    applied forward. Fitting it on the evaluation week would both leak the answer
    into a later backtest and learn a 7-day shape, and 584 series have no fully
    in-stock day even across the 90 training days.
    """
    return next(iter(config.source.files))


def recover_split(
    split: str,
    method: Method,
    config: DataConfig | None = None,
) -> tuple[Path, pl.DataFrame]:
    """Fit on the training split and write the recovered daily table, one file per city."""
    config = config or data_config()
    recoverer = DemandRecoverer(method=method, config=config).fit(
        _city_chunks(fit_split(config), config, FitColumns)
    )
    out_dir = recovered_dir(split, config)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("city_id=*.parquet"):
        stale.unlink()

    written = []
    for chunk in _city_chunks(split, config, TRANSFORM_COLUMNS):
        table = recoverer.transform(chunk)
        city = int(chunk["city_id"][0])
        path = out_dir / f"city_id={city}.parquet"
        table.write_parquet(path, compression="zstd")
        written.append(
            table.select("is_censored", "is_capped", "sale_recorded", "demand_recovered")
        )

    summary = pl.concat(written)
    log.info(
        "split recovered",
        split=split,
        method=method,
        rows=summary.height,
        censored_days=int(summary["is_censored"].sum()),
        capped_days=int(summary["is_capped"].sum()),
        recorded_total=float(summary["sale_recorded"].sum()),
        recovered_total=float(summary["demand_recovered"].sum()),
    )
    return out_dir, summary


def scan_recovered(split: str, config: DataConfig | None = None) -> pl.LazyFrame:
    config = config or data_config()
    files = sorted(recovered_dir(split, config).glob("city_id=*.parquet"))
    if not files:
        raise FileNotFoundError(f"no recovered parquet for {split}. Run `fresh recover` first.")
    return pl.scan_parquet(files)


def uplift_by_stockout_hours(split: str, config: DataConfig) -> pl.DataFrame:
    """Recorded and recovered demand against how much of the day was out of stock."""
    return (
        scan_recovered(split, config)
        .group_by("oos_hours_window")
        .agg(
            pl.len().alias("days"),
            pl.col("sale_recorded").mean().alias("mean_recorded"),
            pl.col("demand_recovered").mean().alias("mean_recovered"),
            pl.col("is_capped").mean().alias("capped_share"),
        )
        .sort("oos_hours_window")
        .collect()
    )


def class_migration(split: str, config: DataConfig) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Demand classes on recovered demand, and the move from the raw-sales classes."""
    from fresh.prepare import scan

    raw = classify(scan(split, config), "sale_amount", config).select(
        "series_id", pl.col("demand_class").alias("class_raw")
    )
    recovered = classify(scan_recovered(split, config), "demand_recovered", config)
    moved = (
        recovered.select("series_id", pl.col("demand_class").alias("class_recovered"))
        .join(raw, on="series_id", how="inner")
        .group_by("class_raw", "class_recovered")
        .agg(pl.len().alias("series"))
        .sort("series", descending=True)
    )
    return recovered, moved


# -- figures ------------------------------------------------------------------


def _plot_method_choice(scores: pl.DataFrame, split: str, out: Path) -> Path:
    import matplotlib.pyplot as plt

    labels = {
        BASELINE_LABEL: "No recovery (recorded sales)",
        "profile": "Intraday profile",
        "tobit": "Censored likelihood (Tobit)",
    }
    colours = {BASELINE_LABEL: charts.MUTED, "profile": charts.ACCENT, "tobit": charts.WARN}
    present = [c for c in (*CLASS_ORDER, "all") if c in set(scores["demand_class"])]
    methods = [m for m in (BASELINE_LABEL, "profile", "tobit") if m in set(scores["method"])]

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    width = 0.8 / len(methods)
    positions = np.arange(len(present), dtype=float)
    for index, method in enumerate(methods):
        part = scores.filter(pl.col("method") == method)
        values = [
            float(part.filter(pl.col("demand_class") == name)["wape"][0]) * 100 for name in present
        ]
        offset = (index - (len(methods) - 1) / 2) * width
        bars = ax.bar(
            positions + offset,
            values,
            width=width * 0.92,
            color=colours[method],
            label=labels[method],
        )
        for bar, value in zip(bars, values, strict=True):
            ax.annotate(
                f"{value:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 2.5),
                textcoords="offset points",
                ha="center",
                fontsize=7.5,
                color=charts.MUTED,
            )
    ax.set_xticks(positions)
    ax.set_xticklabels(
        ["All classes" if n == "all" else n.replace("_", " ").capitalize() for n in present]
    )
    ax.set_ylim(0, max(scores["wape"]) * 118)
    ax.legend(loc="upper left", ncol=1)

    overall = scores.filter(pl.col("demand_class") == "all").sort("wape")
    winner, best = str(overall["method"][0]), float(overall["wape"][0]) * 100
    baseline = (
        float(
            scores.filter(
                (pl.col("method") == BASELINE_LABEL) & (pl.col("demand_class") == "all")
            )["wape"][0]
        )
        * 100
    )
    days = int(overall["test_days"][0])
    series = int(overall["series"][0])
    charts.titled(
        ax,
        f"{labels[winner].split(' (')[0]} recovers hidden demand to {best:.1f}% error, "
        f"against {baseline:.1f}% for leaving it censored",
        "Demand class of the series",
        "Weighted absolute percentage error\nagainst known demand (%)",
        note=(
            f"Masking test on {days:,} fully in-stock days from {series:,} series, sampled evenly "
            "across demand classes. Each test day had real hours blanked out using a stockout "
            "pattern copied from a censored day in the same category, and both methods were "
            "fitted on the masked data, so no method could see the answer it is scored against. "
            "Lower is better. A method only earns its place by beating the grey bar, which is "
            "what a forecaster sees if censoring is ignored."
        ),
    )
    return charts.save(fig, out / f"recovery_method_choice_{split}.png")


def _plot_uplift(table: pl.DataFrame, split: str, config: DataConfig, out: Path) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    hours = table["oos_hours_window"].to_list()
    recorded = table["mean_recorded"].to_list()
    recovered = table["mean_recovered"].to_list()
    clean = recorded[0]

    ax.bar(hours, recorded, width=0.78, color=charts.MUTED, label="Recorded sales")
    ax.bar(
        hours,
        [r - s for r, s in zip(recovered, recorded, strict=True)],
        bottom=recorded,
        width=0.78,
        color=charts.ACCENT,
        label="Demand recovery adds",
    )
    ax.axhline(clean, color=charts.INK, linestyle="--", linewidth=1.5, zorder=5)
    ax.set_xticks(hours[:: 2 if len(hours) > 14 else 1])
    ax.set_ylim(0, max(recovered) * 1.3)
    handles, texts = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([0], [0], color=charts.INK, linestyle="--", linewidth=1.5))
    texts.append(f"Fully in stock: {clean:.2f} units/day")
    ax.legend(handles, texts, loc="upper right")

    worst = len(hours) - 1
    peak = int(np.argmax(recovered))
    # Stated rather than assumed: the claim in the title only holds if it is true of
    # every bar, and on another split it might not be.
    lowest = min(recovered)
    headline = (
        "Once the censoring is undone, a day that ran out of stock is a busier day "
        "than one that never did"
        if lowest >= clean
        else "Recovery lifts the days a stockout flattened, most of all the worst of them"
    )
    charts.titled(
        ax,
        headline,
        f"Hours out of stock (of {len(config.recover_hour_range)} read for recovery)",
        "Mean demand per store-product-day\n(normalized units)",
        note=(
            f"The {split} split, every store-product-day. Recorded sales collapse to "
            f"{recorded[worst]:.2f} units on a day that was empty for all {hours[worst]} hours, "
            f"{(1 - recorded[worst] / clean) * 100:.0f}% below a fully stocked day; recovery puts "
            f"them at {recovered[worst]:.2f}. Recovered demand peaks at {max(recovered):.2f} units "
            f"on days that lost {hours[peak]} hours, "
            f"{max(recovered) / clean:.1f} times a fully stocked day, because a shelf empties when "
            "demand is high. The last two bars fall back because almost nothing was observed to "
            "scale up, so those days are set to the series' own fully stocked level instead."
        ),
    )
    return charts.save(fig, out / f"recovered_demand_uplift_{split}.png")


def _plot_class_migration(moved: pl.DataFrame, split: str, out: Path) -> Path:
    import matplotlib.pyplot as plt

    present_raw = [c for c in CLASS_ORDER if c in set(moved["class_raw"])]
    present_rec = [c for c in CLASS_ORDER if c in set(moved["class_recovered"])]
    grid = np.zeros((len(present_raw), len(present_rec)))
    index_raw = {name: i for i, name in enumerate(present_raw)}
    index_rec = {name: i for i, name in enumerate(present_rec)}
    for row in moved.iter_rows(named=True):
        if row["class_raw"] in index_raw and row["class_recovered"] in index_rec:
            grid[index_raw[row["class_raw"]], index_rec[row["class_recovered"]]] = row["series"]
    shares = grid / np.maximum(grid.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    image = ax.imshow(shares * 100, cmap="BuGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(present_rec)))
    ax.set_xticklabels([n.replace("_", " ").capitalize() for n in present_rec])
    ax.set_yticks(range(len(present_raw)))
    ax.set_yticklabels([n.replace("_", " ").capitalize() for n in present_raw])
    ax.grid(visible=False)
    for i in range(len(present_raw)):
        for j in range(len(present_rec)):
            if grid[i, j] == 0:
                continue
            ax.annotate(
                f"{shares[i, j] * 100:.0f}%\n{int(grid[i, j]):,}",
                xy=(j, i),
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if shares[i, j] > 0.55 else charts.INK,
            )
    bar = fig.colorbar(image, ax=ax, pad=0.02)
    bar.set_label("Share of the row's series (%)", fontsize=9, color=charts.INK)
    bar.outline.set_visible(False)

    total = int(grid.sum())
    changed = int(moved.filter(pl.col("class_raw") != pl.col("class_recovered"))["series"].sum())
    # Croston and TSB are built for intermittent and lumpy demand. How many series
    # they are worth running on is the practical consequence of this figure, so it is
    # measured here rather than asserted in the ADR.
    sparse = ("intermittent", "lumpy")
    before = int(moved.filter(pl.col("class_raw").is_in(sparse))["series"].sum())
    after = int(moved.filter(pl.col("class_recovered").is_in(sparse))["series"].sum())
    charts.titled(
        ax,
        f"Censoring was inventing intermittent demand: {before:,} series look intermittent\n"
        f"or lumpy on recorded sales, {after:,} once the stockouts are undone",
        "Demand class on recovered demand",
        "Demand class on recorded sales",
        note=(
            f"Each row is the series classified into that class on raw sales, and shows where "
            f"they land once stockout censoring is undone. Percentages are of the row. "
            f"{changed:,} of {total:,} series change class. The same Syntetos-Boylan cut points "
            f"are used on both columns, so every move comes from the demand values rather than "
            f"from a changed rule. Intermittent and lumpy demand together fall from "
            f"{before / total * 100:.1f}% of series to {after / total * 100:.1f}%, which is how "
            "many series the intermittent-demand forecasters are worth running on."
        ),
    )
    return charts.save(fig, out / f"demand_class_migration_{split}.png")


# -- orchestration ------------------------------------------------------------


@dataclass
class RecoveryRun:
    """What one `fresh recover` produced: the method it chose and where it wrote."""

    split: str
    method: Method
    facts: dict[str, object]
    made: dict[str, Path]


def run(
    split: str = "train",
    method: Method | None = None,
    config: DataConfig | None = None,
    run_masking_test: bool = True,
) -> RecoveryRun:
    """The whole of Phase 2 for one split: choose a method, apply it, report it."""
    config = config or data_config()
    charts.apply_style()
    tables = config.paths.reports / "tables"
    figures = config.paths.reports / "figures"
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)

    made: dict[str, Path] = {}
    scores: pl.DataFrame | None = None
    if run_masking_test:
        # Scored on the split the recoverers are fitted on, whichever split is being
        # written: the evaluation week is 7 days and holds too few fully in-stock
        # days per series to mask and still have a shape left to learn from.
        scored_on = fit_split(config)
        scores, by_hours = masking.run(scored_on, config)
        scores.write_csv(tables / f"recovery_masking_test_{scored_on}.csv")
        by_hours.write_csv(tables / f"recovery_masking_by_hours_{scored_on}.csv")
        made["method_choice"] = _plot_method_choice(scores, scored_on, figures)
        chosen: Method = method or _as_method(masking.choose(scores))
    elif method is None:
        raise ValueError("pass --method when the masking test is skipped: nothing can choose one")
    else:
        chosen = method

    _, summary = recover_split(split, chosen, config)
    uplift = uplift_by_stockout_hours(split, config)
    uplift.write_csv(tables / f"recovery_uplift_by_hours_{split}.csv")
    made["uplift"] = _plot_uplift(uplift, split, config, figures)

    recovered_classes, moved = class_migration(split, config)
    recovered_classes.write_parquet(tables / f"demand_classes_recovered_{split}.parquet")
    moved.write_csv(tables / f"demand_class_migration_{split}.csv")
    made["class_migration"] = _plot_class_migration(moved, split, figures)

    facts = _facts(split, chosen, summary, uplift, moved, scores)
    made["facts"] = tables / f"recovery_facts_{split}.json"
    made["facts"].write_text(json.dumps(facts, indent=2, default=str))
    log.info("recovery complete", split=split, method=chosen, figures=len(made) - 1)
    return RecoveryRun(split=split, method=chosen, facts=facts, made=made)


def _as_method(name: str) -> Method:
    if name == BASELINE_LABEL:
        raise ValueError(
            "the masking test ranked doing nothing above both recoverers. "
            "That is a result, not a method: report it instead of shipping a recoverer."
        )
    if name == "profile":
        return "profile"
    if name == "tobit":
        return "tobit"
    raise ValueError(f"unknown method {name!r}")


def _facts(
    split: str,
    method: Method,
    summary: pl.DataFrame,
    uplift: pl.DataFrame,
    moved: pl.DataFrame,
    scores: pl.DataFrame | None,
) -> dict[str, object]:
    recorded = float(summary["sale_recorded"].sum())
    recovered = float(summary["demand_recovered"].sum())
    censored = summary.filter(pl.col("is_censored"))
    facts: dict[str, object] = {
        "split": split,
        "method": method,
        "rows": summary.height,
        "censored_days": censored.height,
        "censored_day_share": censored.height / summary.height,
        "capped_days": int(summary["is_capped"].sum()),
        "capped_day_share": as_float(summary["is_capped"].mean()),
        "recorded_total": recorded,
        "recovered_total": recovered,
        "hidden_demand_share": recovered / recorded - 1.0,
        "hidden_demand_share_on_censored_days": (
            as_float(censored["demand_recovered"].sum())
            / as_float(censored["sale_recorded"].sum())
            - 1.0
            if censored.height
            else 0.0
        ),
        "mean_recorded_clean_day": as_float(uplift["mean_recorded"][0]),
        "mean_recovered_worst_day": as_float(uplift["mean_recovered"][-1]),
        "mean_recorded_worst_day": as_float(uplift["mean_recorded"][-1]),
        "series_changing_demand_class": int(
            moved.filter(pl.col("class_raw") != pl.col("class_recovered"))["series"].sum()
        ),
        "series_classified": int(moved["series"].sum()),
        "intermittent_or_lumpy_series_raw": int(
            moved.filter(pl.col("class_raw").is_in(("intermittent", "lumpy")))["series"].sum()
        ),
        "intermittent_or_lumpy_series_recovered": int(
            moved.filter(pl.col("class_recovered").is_in(("intermittent", "lumpy")))[
                "series"
            ].sum()
        ),
    }
    if scores is not None:
        overall = scores.filter(pl.col("demand_class") == "all")
        facts["masking_test"] = {
            "test_days": int(overall["test_days"][0]),
            "series": int(overall["series"][0]),
            "mean_masked_hours": float(overall["mean_masked_hours"][0]),
            "wape": {
                str(row["method"]): float(row["wape"]) for row in overall.iter_rows(named=True)
            },
            "bias": {
                str(row["method"]): float(row["bias"]) for row in overall.iter_rows(named=True)
            },
        }
    return facts
