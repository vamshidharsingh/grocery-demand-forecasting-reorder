"""Turn the backtest into the tables, figures and facts the README and ADR quote.

Pooling across folds is done on the underlying sums rather than by averaging rates.
A fold's WAPE is its absolute error over its demand, and `mean_demand * days` gives
that demand back, so the three folds can be combined exactly instead of by taking a
mean of three ratios, which would weight a quiet week the same as a busy one.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib.patches import Patch

from fresh import backtest, charts, logs
from fresh.config import DataConfig, data_config
from fresh.metrics import QUANTILES, quantile_column
from fresh.recover import as_float

log = logs.get("forecast")

MODEL_LABELS = {
    "seasonal_naive": "Same weekday last week",
    "moving_average": "Average of the last 7 days",
    "ets": "ETS per series",
    "tsb": "TSB (intermittent demand)",
    "lgbm_raw": "Global model, trained on recorded sales",
    "lgbm_raw_conformal": "Global model on recorded sales, calibrated",
    "lgbm_recovered": "Global model, trained on recovered demand",
    "lgbm_recovered_conformal": "Global model on recovered demand, calibrated",
}
MODEL_ORDER = (
    "seasonal_naive",
    "moving_average",
    "lgbm_raw",
    "lgbm_raw_conformal",
    "lgbm_recovered",
    "lgbm_recovered_conformal",
)
ABLATION = ("lgbm_raw", "lgbm_recovered")
# Colour marks which column a model was trained on, never whether it did well.
# Green-for-good and red-for-bad are used elsewhere in this project for outcomes;
# using them here would say the recorded-sales arm is the bad one, and on in-stock
# days it is the better one. Grey is for the rules of thumb.
BASELINE_COLOUR = charts.MUTED
RAW_COLOUR = "#1d4ed8"
RECOVERED_COLOUR = charts.ACCENT
TRAINED_ON = {
    "lgbm_raw": "Trained on recorded sales",
    "lgbm_recovered": "Trained on recovered demand",
}


def _colour(model: str) -> str:
    if model.startswith(("seasonal", "moving", "ets", "tsb")):
        return BASELINE_COLOUR
    return RAW_COLOUR if "raw" in model else RECOVERED_COLOUR


CLASS_ORDER = ("smooth", "erratic", "intermittent", "lumpy", "too_sparse")

# Metrics that are a ratio of two sums, so they pool through those sums.
RATE_METRICS = ("wape", "bias")
# Metrics that are already a mean over rows, so they pool as a days-weighted mean.
MEAN_METRICS = (
    "mase",
    "coverage_80",
    "pinball_mean",
    "mean_demand",
    "mean_forecast",
    *[f"below_{quantile_column(q)}" for q in QUANTILES],
    *[f"pinball_{quantile_column(q)}" for q in QUANTILES],
)


def pool(scored: pl.DataFrame, by: tuple[str, ...] = ("model",)) -> pl.DataFrame:
    """Combine folds into one row per group, exactly rather than by averaging rates."""
    weight = pl.col("mean_demand") * pl.col("days")
    aggregations = [
        pl.col("days").sum().alias("days"),
        pl.col("series").max().alias("series"),
        pl.len().alias("folds"),
    ]
    aggregations += [
        ((pl.col(name) * weight).sum() / weight.sum()).alias(name)
        for name in RATE_METRICS
        if name in scored.columns
    ]
    aggregations += [
        ((pl.col(name) * pl.col("days")).sum() / pl.col("days").sum()).alias(name)
        for name in MEAN_METRICS
        if name in scored.columns
    ]
    return scored.group_by(by).agg(aggregations).sort(list(by))


def _share(fraction: float) -> str:
    """A fraction as words where they read better than a number: a third, not 33%."""
    words = {2: "half", 3: "a third", 4: "a quarter", 5: "a fifth"}
    for denominator, word in words.items():
        if abs(fraction - 1 / denominator) < 0.02:
            return word
    return f"{fraction * 100:.0f}%"


def _ordered(frame: pl.DataFrame, column: str, order: tuple[str, ...]) -> list[str]:
    present = set(frame[column].to_list())
    return [name for name in order if name in present]


def _value(frame: pl.DataFrame, model: str, column: str) -> float:
    return as_float(frame.filter(pl.col("model") == model)[column][0])


# -- figures ------------------------------------------------------------------


def _plot_model_comparison(pooled: pl.DataFrame, split: str, out: Path) -> Path:
    """Accuracy and bias side by side. Bias is read against zero, not against size."""
    import matplotlib.pyplot as plt

    models = _ordered(pooled, "model", MODEL_ORDER)
    wape = [_value(pooled, m, "wape") * 100 for m in models]
    bias = [_value(pooled, m, "bias") * 100 for m in models]
    labels = [MODEL_LABELS[m] for m in models]
    colours = [_colour(m) for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8), sharey=True)
    positions = np.arange(len(models), dtype=float)
    for ax, values, title, unit in (
        (axes[0], wape, "Accuracy: absolute error", "Weighted absolute percentage error (%)"),
        (axes[1], bias, "Bias: systematic over or under forecasting", "Bias (% of demand)"),
    ):
        ax.barh(positions, values, color=colours, height=0.68)
        ax.set_yticks(positions)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(unit)
        ax.set_title(title, fontsize=10.5, color=charts.INK)
        for position, value in zip(positions, values, strict=True):
            ax.annotate(
                f"{value:+.1f}" if "Bias" in title else f"{value:.1f}",
                xy=(value, position),
                xytext=(4 if value >= 0 else -4, 0),
                textcoords="offset points",
                va="center",
                ha="left" if value >= 0 else "right",
                fontsize=8.5,
                color=charts.MUTED,
            )
    axes[1].axvline(0, color=charts.INK, linewidth=1.2)
    axes[1].tick_params(axis="y", length=0)
    span = max(abs(min(bias)), abs(max(bias))) * 1.45
    axes[1].set_xlim(-span, span)
    axes[0].set_xlim(0, max(wape) * 1.18)

    handles = [
        Patch(facecolor=BASELINE_COLOUR, label="Rule of thumb, no model"),
        Patch(facecolor=RAW_COLOUR, label=TRAINED_ON["lgbm_raw"]),
        Patch(facecolor=RECOVERED_COLOUR, label=TRAINED_ON["lgbm_recovered"]),
    ]
    # Below the axes, not inside them: in the panel it sat on top of a data label.
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        fontsize=9,
        frameon=False,
    )

    best = min(models, key=lambda m: _value(pooled, m, "wape"))
    best_wape = _value(pooled, best, "wape") * 100
    naive = _value(pooled, "seasonal_naive", "wape") * 100
    better = (naive - best_wape) / naive
    fig.suptitle(
        f"One model across all 50,000 series cuts the error of the weekday rule of "
        f"thumb by {_share(better)}, from {naive:.1f}% to {best_wape:.1f}%",
        x=0.0,
        ha="left",
        fontsize=12.5,
        fontweight="bold",
        color=charts.INK,
    )
    fig.text(
        0.0,
        -0.075,
        f"{int(as_float(pooled['folds'].max()))} rolling weeks, "
        f"{int(as_float(pooled['days'].max())):,} store-product-days, scored on days that "
        "were fully in stock, where recorded sales and recovered demand are the same "
        "number. Left: how far the middle forecast lands from demand, as a share of "
        "demand; lower is better. Right: whether it is systematically high or low, where "
        "zero is the target and the sign matters more than the size. Both baselines run "
        "high because a week-old reading of a series is a poor guide to it. The two "
        "global models differ only in which column they were trained on; the chart below "
        "is where that difference shows.",
        ha="left",
        va="top",
        fontsize=9,
        color=charts.MUTED,
        wrap=True,
        transform=fig.transFigure,
    )
    fig.tight_layout()
    return charts.save(fig, out / f"forecast_model_comparison_{split}.png")


def _plot_ablation(in_stock: pl.DataFrame, censored: pl.DataFrame, split: str, out: Path) -> Path:
    """The core result: which column to train on, measured on both kinds of day."""
    import matplotlib.pyplot as plt

    panels = (
        ("Days the shelf stayed full", in_stock),
        ("Days the shelf ran empty", censored),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True)
    for ax, (title, table) in zip(axes, panels, strict=True):
        values = [_value(table, m, "wape") * 100 for m in ABLATION]
        bars = ax.bar(
            [0, 1],
            values,
            width=0.56,
            color=[RAW_COLOUR, RECOVERED_COLOUR],
        )
        for bar, value in zip(bars, values, strict=True):
            ax.annotate(
                f"{value:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=10,
                color=charts.INK,
            )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Trained on\nrecorded sales", "Trained on\nrecovered demand"])
        ax.tick_params(axis="x", length=0)
        ax.set_title(
            f"{title}\n{int(as_float(table['days'].max())):,} days",
            fontsize=10.5,
            color=charts.INK,
        )
        ax.set_ylim(0, max(values) * 1.3)
    axes[0].set_ylabel("Weighted absolute percentage error (%)\nlower is better")

    clean_gap = (
        _value(in_stock, "lgbm_recovered", "wape") - _value(in_stock, "lgbm_raw", "wape")
    ) * 100
    out_gap = (
        _value(censored, "lgbm_raw", "wape") - _value(censored, "lgbm_recovered", "wape")
    ) * 100
    fig.suptitle(
        f"Recovering demand helps by {out_gap:.1f} points on the days the shelf ran "
        f"empty and costs {abs(clean_gap):.1f} on the days it did not",
        x=0.0,
        ha="left",
        fontsize=12.5,
        fontweight="bold",
        color=charts.INK,
    )
    fig.text(
        0.0,
        -0.05,
        "The same model, the same features, the same settings: the only difference is "
        "whether it learned from the sales the tills recorded or from the demand "
        "recovered behind the stockouts. Both are scored against recovered demand. "
        "The split is not a contradiction. Days that run out are busier days, so judging "
        "a forecast only on the days that stayed in stock judges it on the quiet half of "
        "the week, which flatters a model trained to under-shoot. The days the shelf ran "
        "empty are the days a reorder decision is actually about, and they are the "
        "majority here. Phase 5 prices both kinds of error in money.",
        ha="left",
        va="top",
        fontsize=9,
        color=charts.MUTED,
        wrap=True,
        transform=fig.transFigure,
    )
    fig.tight_layout()
    return charts.save(fig, out / f"forecast_ablation_{split}.png")


def _plot_ablation_by_class(by_class: pl.DataFrame, split: str, out: Path) -> Path:
    """Where the recovered-demand model earns its keep, series type by series type."""
    import matplotlib.pyplot as plt

    classes = _ordered(by_class, "demand_class", CLASS_ORDER)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    width = 0.38
    positions = np.arange(len(classes), dtype=float)
    for index, model in enumerate(ABLATION):
        values = [
            as_float(
                by_class.filter((pl.col("model") == model) & (pl.col("demand_class") == name))[
                    "wape"
                ][0]
            )
            * 100
            for name in classes
        ]
        bars = ax.bar(
            positions + (index - 0.5) * width,
            values,
            width=width * 0.92,
            color=_colour(model),
            label=TRAINED_ON[model],
        )
        for bar, value in zip(bars, values, strict=True):
            ax.annotate(
                f"{value:.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=charts.MUTED,
            )
    ax.set_xticks(positions)
    ax.set_xticklabels([name.replace("_", " ").capitalize() for name in classes])
    ax.legend(loc="upper left")

    gaps = {
        name: (
            as_float(
                by_class.filter(
                    (pl.col("model") == "lgbm_raw") & (pl.col("demand_class") == name)
                )["wape"][0]
            )
            - as_float(
                by_class.filter(
                    (pl.col("model") == "lgbm_recovered") & (pl.col("demand_class") == name)
                )["wape"][0]
            )
        )
        * 100
        for name in classes
    }
    best = max(gaps, key=lambda name: gaps[name])
    charts.titled(
        ax,
        f"On the days the shelf ran empty, recovery helps {best} demand most, "
        f"by {gaps[best]:.1f} points",
        "Demand class of the series",
        "Weighted absolute percentage error (%)\nlower is better",
        note=(
            "Scored on days a stockout touched, which is where the two training columns "
            "disagree. Smooth series sell steadily and are the bulk of the estate; lumpy "
            "and intermittent ones sell rarely and in bursts, so their percentage errors "
            "are large whatever the model does. The green bar sitting lower means the "
            "recovered-demand model was the closer of the two."
        ),
    )
    return charts.save(fig, out / f"forecast_ablation_by_class_{split}.png")


def _plot_calibration(pooled: pl.DataFrame, split: str, out: Path) -> Path:
    """Nominal against actual, per quantile, before and after conformal calibration.

    Drawn on evenly spaced positions rather than on the quantile values themselves,
    so the 90% and 95% labels do not collide.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    positions = np.arange(len(QUANTILES), dtype=float)
    nominal = [q * 100 for q in QUANTILES]
    ax.plot(
        positions,
        nominal,
        color=charts.INK,
        linestyle="--",
        linewidth=1.3,
        label="What was asked for",
    )
    shown = [
        m for m in ("lgbm_recovered", "lgbm_recovered_conformal") if m in set(pooled["model"])
    ]
    for model, colour, marker in zip(
        shown, (RECOVERED_COLOUR, charts.WARN), ("s", "o"), strict=False
    ):
        actual = [_value(pooled, model, f"below_{quantile_column(q)}") * 100 for q in QUANTILES]
        ax.plot(
            positions,
            actual,
            color=colour,
            marker=marker,
            markersize=5,
            linewidth=2.0,
            label=MODEL_LABELS[model],
        )
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{int(n)}%" for n in nominal])
    ax.set_xlim(-0.2, len(QUANTILES) - 0.8)
    ax.legend(loc="upper left")

    calibrated = "lgbm_recovered_conformal" if len(shown) > 1 else "lgbm_recovered"
    before = _value(pooled, "lgbm_recovered", "coverage_80") * 100
    after = _value(pooled, calibrated, "coverage_80") * 100
    worst = max(
        (abs(_value(pooled, calibrated, f"below_{quantile_column(q)}") - q) * 100, q)
        for q in QUANTILES
    )
    charts.titled(
        ax,
        f"Calibration brings the 80% range from {before:.0f}% to {after:.0f}% coverage; "
        f"the {int(worst[1] * 100)}% line stays {worst[0]:.0f} points out",
        "Quantile the model was asked for",
        "Share of days demand actually\nlanded at or below it (%)",
        note=(
            "A reorder policy orders to a service level, so a 90th percentile has to "
            "really hold 90% of outcomes. Points above the dashed line are levels the "
            "model sets too high. Calibration shifts each one by what a held-out "
            "fortnight says it was missing by, which fixes the 80% range but cannot fix "
            "the low quantiles: demand that is zero on most days has no meaningful 10th "
            "percentile for an additive offset to find."
        ),
    )
    return charts.save(fig, out / f"forecast_calibration_{split}.png")


def _plot_by_horizon(by_horizon: pl.DataFrame, split: str, out: Path) -> Path:
    """Error per day ahead, for the four models that differ from each other.

    The calibrated variants are left off: they track their plain versions closely
    enough that six lines on one chart hid the shape rather than showing it, and
    calibration has a chart of its own.
    """
    import matplotlib.pyplot as plt

    styles = (
        ("seasonal_naive", BASELINE_COLOUR, ":", "x"),
        ("moving_average", BASELINE_COLOUR, "-", "^"),
        ("lgbm_raw", RAW_COLOUR, "-", "s"),
        ("lgbm_recovered", RECOVERED_COLOUR, "-", "o"),
    )
    present = set(by_horizon["model"].to_list())

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for model, colour, line, marker in styles:
        if model not in present:
            continue
        part = by_horizon.filter(pl.col("model") == model).sort("horizon")
        ax.plot(
            part["horizon"].to_list(),
            [as_float(v) * 100 for v in part["wape"].to_list()],
            color=colour,
            linestyle=line,
            marker=marker,
            markersize=5,
            linewidth=2.0,
            label=MODEL_LABELS[model],
        )
    ax.set_xticks(list(range(1, 8)))
    # Below the axes: inside, the legend covered the baselines it was labelling.
    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=4,
        fontsize=8.5,
        frameon=False,
    )

    best = by_horizon.filter(pl.col("model") == "lgbm_recovered").sort("horizon")
    values = [as_float(v) * 100 for v in best["wape"].to_list()]
    peak = int(as_float(best["horizon"][int(np.argmax(values))]))
    charts.titled(
        ax,
        f"Error does not simply grow with distance: the models are worst {peak} days out, not 7",
        "Days ahead being forecast",
        "Weighted absolute percentage error (%)",
        note=(
            f"Each model forecasts all seven days from one origin, so day 7 works from a "
            f"week-old picture of the series. The hump at day {peak} is not distance "
            "though: the folds all stand on the same weekday, so each horizon lands on a "
            "fixed day of the week and this chart mixes the two effects together. "
            "Separating them would need origins on every weekday, which 90 days of "
            "history does not allow at three non-overlapping folds. The reorder engine "
            "should read the horizon matching its lead time rather than an average."
        ),
        note_y=-0.075,
    )
    return charts.save(fig, out / f"forecast_wape_by_horizon_{split}.png")


def _plot_importance(importance: pl.DataFrame, split: str, out: Path, top: int = 15) -> Path:
    import matplotlib.pyplot as plt

    shown = importance.head(top)
    pretty = {
        "roll_mean_28": "Average demand, last 28 days",
        "roll_mean_14": "Average demand, last 14 days",
        "roll_mean_7": "Average demand, last 7 days",
        "roll_std_28": "Variability of demand, last 28 days",
        "roll_std_14": "Variability of demand, last 14 days",
        "roll_std_7": "Variability of demand, last 7 days",
        "roll_min_7": "Quietest of the last 7 days",
        "roll_max_7": "Busiest of the last 7 days",
        "discount_clean": "Discount on the day being forecast",
        "weekday": "Day of the week",
        "horizon": "How many days ahead",
        "same_weekday_mean": "Average on this weekday",
        "store_mean_28": "Store's average demand, last 28 days",
        "store_mean_7": "Store's average demand, last 7 days",
        "category_mean_28": "Category average, last 28 days",
        "category_mean_7": "Category average, last 7 days",
        "trend_7_over_28": "Recent week against the last month",
        "nonzero_share_28": "Days with any sale, last 28",
        "censored_share_28": "Days touched by a stockout, last 28",
        "oos_hours_mean_7": "Hours out of stock a day, last 7",
        "oos_hours_mean_28": "Hours out of stock a day, last 28",
        "demand_class_code": "Demand class",
        "history_days": "Days of history available",
        "holiday_flag": "Holiday or weekend",
        "activity_flag": "Promotion running",
        "on_discount": "Any discount that day",
        "first_category_id": "Product category",
        "second_category_id": "Product sub-category",
        "lag_1": "Demand yesterday",
        "lag_14": "Demand a fortnight ago",
        "lag_21": "Demand three weeks ago",
        "lag_28": "Demand four weeks ago",
    }
    pretty.update({f"lag_{n}": f"Demand {n} days ago" for n in range(2, 8)})
    labels = [pretty.get(name, name.replace("_", " ")) for name in shown["feature"]]
    shares = [v * 100 for v in shown["share"].to_list()]

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    positions = np.arange(len(labels), dtype=float)
    ax.barh(positions, shares, color=RECOVERED_COLOUR, height=0.7)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for position, share in zip(positions, shares, strict=True):
        ax.annotate(
            f"{share:.1f}%",
            xy=(share, position),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=charts.MUTED,
        )
    ax.set_xlim(0, max(shares) * 1.2)
    top_three = sum(shares[:3])
    stockout_features = [
        label
        for name, label in zip(shown["feature"], labels, strict=True)
        if name.startswith(("oos_", "censored_"))
    ]
    stockout_note = (
        f"Features built from the stockout history reach the list "
        f"({stockout_features[0].lower()}): the model is reading how much of a series' "
        "recent demand was recovered rather than observed."
        if stockout_features
        else "No feature built from the stockout history reaches this list. The "
        "recovery shows up inside the demand numbers themselves rather than as a "
        "separate signal the model picks out."
    )
    charts.titled(
        ax,
        f"The model runs on recent demand: the top three features carry {top_three:.0f}% of it",
        "Share of the model's total split gain (%)",
        f"Top {len(labels)} of {importance.height} features",
        note=(
            "Gain importance of the middle-quantile model, the one read as the point "
            "forecast. Gain says where the trees found a split worth making, not what "
            f"causes demand. {stockout_note}"
        ),
    )
    return charts.save(fig, out / f"forecast_feature_importance_{split}.png")


# -- orchestration ------------------------------------------------------------


def _write_tables(results: dict[str, pl.DataFrame], prefix: str, tables: Path) -> None:
    for key, table in results.items():
        table.write_csv(tables / f"{prefix}_{key}.csv")


def _facts(
    pooled: pl.DataFrame,
    censored: pl.DataFrame,
    by_class: pl.DataFrame,
    label: str,
) -> dict[str, object]:
    models = _ordered(pooled, "model", MODEL_ORDER)
    facts: dict[str, object] = {
        "run": label,
        "folds": int(as_float(pooled["folds"].max())),
        "scored_days_per_model": int(as_float(pooled["days"].max())),
        "series": int(as_float(pooled["series"].max())),
        "in_stock_days": {
            model: {
                "wape": _value(pooled, model, "wape"),
                "bias": _value(pooled, model, "bias"),
                "mase": _value(pooled, model, "mase"),
                "pinball_mean": _value(pooled, model, "pinball_mean"),
                "coverage_80": _value(pooled, model, "coverage_80"),
            }
            for model in models
        },
        "one_sided_coverage": {
            model: {
                quantile_column(q): _value(pooled, model, f"below_{quantile_column(q)}")
                for q in QUANTILES
            }
            for model in models
            if model.startswith("lgbm_recovered")
        },
        "ablation_bias_by_class": {
            name: {
                model: float(
                    by_class.filter((pl.col("model") == model) & (pl.col("demand_class") == name))[
                        "bias"
                    ][0]
                )
                for model in ABLATION
            }
            for name in _ordered(by_class, "demand_class", CLASS_ORDER)
        },
    }
    facts["stockout_days"] = {
        model: {
            "days": int(as_float(censored.filter(pl.col("model") == model)["days"][0])),
            "wape": _value(censored, model, "wape"),
            "bias": _value(censored, model, "bias"),
            "pinball_mean": _value(censored, model, "pinball_mean"),
        }
        for model in _ordered(censored, "model", MODEL_ORDER)
    }
    return facts


def _report(
    results: dict[str, pl.DataFrame],
    label: str,
    config: DataConfig,
    importance: pl.DataFrame | None = None,
) -> dict[str, Path]:
    charts.apply_style()
    tables = config.paths.reports / "tables"
    figures = config.paths.reports / "figures"
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    _write_tables(results, f"forecast_{label}", tables)

    pooled = pool(results["in_stock_days_overall"])
    by_horizon = pool(results["in_stock_days_by_horizon"], ("model", "horizon"))
    censored = pool(results["stockout_days_overall"])
    censored_by_class = pool(results["stockout_days_by_class"], ("model", "demand_class"))
    pooled.write_csv(tables / f"forecast_{label}_pooled.csv")
    censored.write_csv(tables / f"forecast_{label}_pooled_stockout_days.csv")
    censored_by_class.write_csv(tables / f"forecast_{label}_pooled_by_class.csv")

    made = {
        "model_comparison": _plot_model_comparison(pooled, label, figures),
        "ablation": _plot_ablation(pooled, censored, label, figures),
        "ablation_by_class": _plot_ablation_by_class(censored_by_class, label, figures),
        "calibration": _plot_calibration(pooled, label, figures),
        "by_horizon": _plot_by_horizon(by_horizon, label, figures),
    }
    if importance is not None and not importance.is_empty():
        importance.write_csv(tables / f"forecast_{label}_feature_importance.csv")
        made["importance"] = _plot_importance(importance, label, figures)

    facts = _facts(pooled, censored, censored_by_class, label)
    path = tables / f"forecast_facts_{label}.json"
    path.write_text(json.dumps(facts, indent=2, default=str))
    made["facts"] = path
    log.info("forecast report written", run=label, figures=len(made) - 1)
    return made


def run_backtest(
    folds: int = backtest.DEFAULT_FOLDS,
    with_slow_models: bool = True,
    config: DataConfig | None = None,
) -> dict[str, Path]:
    config = config or data_config()
    results = backtest.run(config=config, count=folds, with_slow_models=with_slow_models)
    return _report(results, "backtest", config)


def run_final(
    with_slow_models: bool = True,
    config: DataConfig | None = None,
) -> dict[str, Path]:
    config = config or data_config()
    results = backtest.final(config=config, with_slow_models=with_slow_models)
    importance = results.pop("feature_importance", None)
    return _report(results, "eval", config, importance)
