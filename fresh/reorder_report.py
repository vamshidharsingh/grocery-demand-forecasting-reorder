"""What the reorder engine asks for, and why, on the evaluation week.

Phase 4 produces orders, not outcomes. Whether those orders are any good in money is
Phase 5's question, and nothing in here answers it: there is no simulated shelf, no
fill rate and no waste figure, because the dataset has no inventory to start one from
and inventing a starting position would quietly decide the result.

So this reports the policy's behaviour. The quantile the costs ask for, how the
supply rules change the quantity, how the orders respond to stock already on the
shelf, and one series worked end to end in the words the dashboard will use.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date as Date
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib.ticker import FuncFormatter

from fresh import charts, logs
from fresh.backtest import forecasts_dir
from fresh.config import DataConfig, SupplyConfig, data_config, supply_config
from fresh.metrics import POINT_QUANTILE, QUANTILES, quantile_column
from fresh.recover import as_float
from fresh.recover_report import scan_recovered
from fresh.reorder import (
    BINDING_CAP,
    BINDING_MOQ,
    BINDING_PACK,
    UNCONSTRAINED,
    Plan,
    Recommendation,
    crossing_share,
    expiry_risk,
    ordering_quantile,
    orders,
    plan_for,
    quantile_from_grid,
    recommend,
)

log = logs.get("reorder_report")

# Phase 3 chose this arm: better on the 58.5% of days a stockout touched, better on
# every demand class there, and its target is the quantity an order needs. The other
# arm is on disk beside it and this is an argument, not a default to hide, so the
# model is a parameter everywhere below.
DEFAULT_MODEL = "lgbm_recovered_conformal"

# Stock levels the response table sweeps, as multiples of forecast median demand.
POSITION_MULTIPLES = (0.0, 0.5, 1.0, 1.5, 2.0)

BINDING_LABELS = {
    UNCONSTRAINED: "Forecast alone",
    BINDING_PACK: "Rounded to a case",
    BINDING_MOQ: "Supplier minimum",
    BINDING_CAP: "Order cap",
}
BINDING_COLOURS = {
    UNCONSTRAINED: charts.ACCENT,
    BINDING_PACK: charts.ACCENT_LIGHT,
    BINDING_MOQ: charts.WARN,
    BINDING_CAP: charts.BAD,
}


def load_forecasts(split: str, model: str, config: DataConfig) -> pl.DataFrame:
    path = forecasts_dir(config, split) / f"{model}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"no forecasts at {path}. Run `fresh train` for the evaluation week, "
            "or `fresh backtest` for a fold."
        )
    return pl.read_parquet(path)


def demand_split(split: str, config: DataConfig) -> str:
    """The data split holding the demand a forecast set is scored against.

    A forecast set is named by its origin, not by a data split: `eval` is both, but a
    rolling-origin fold stands inside the training split by construction, so
    `fold_2`'s week is training days and its recovered demand is under `train`.
    """
    names = list(config.source.files)
    return names[0] if split not in names else split


def mean_daily_demand(split: str, config: DataConfig) -> pl.DataFrame:
    """Per series, mean recovered demand. The order cap is a multiple of this.

    Recovered rather than recorded: the cap is meant to be a sanity bound on real
    demand, and recorded sales understate it by 30.9% on the training split.
    """
    return (
        scan_recovered(demand_split(split, config), config)
        .group_by("series_id")
        .agg(pl.col("demand_recovered").mean().alias("mean_daily_demand"))
        .collect()
    )


def policy_grid(supply: SupplyConfig) -> pl.DataFrame:
    """The ordering quantile each perishability profile asks for, and why.

    Only the default profile is in use — `category_profiles` is empty because the
    dataset's category ids are encoded integers — but the other profiles are what the
    dashboard's shelf-life slider moves between, so the table shows all of them.
    """
    rows = []
    for name, profile in supply.perishability_profiles.items():
        plan = Plan(
            shelf_life_days=profile.shelf_life_days,
            lead_time_days=profile.lead_time_days,
            review_period_days=supply.defaults.review_period_days,
            case_pack=supply.defaults.case_pack,
            min_order_qty=supply.defaults.min_order_qty,
            max_order_demand_multiple=supply.defaults.max_order_demand_multiple,
        )
        # One unit a day is roughly the median series in this dataset, which makes
        # the residual demand a readable stand-in rather than an abstraction.
        residual = float(plan.residual_days)
        rows.append(
            {
                "profile": name,
                "in_use": name == supply.defaults.profile,
                "shelf_life_days": profile.shelf_life_days,
                "lead_time_days": profile.lead_time_days,
                "protection_days": plan.protection_days,
                "coverage_days": plan.coverage_days,
                "residual_days": plan.residual_days,
                "expiry_risk_at_one_unit_a_day": expiry_risk(residual),
                "ordering_quantile_at_one_unit_a_day": ordering_quantile(residual, supply.costs),
            }
        )
    return pl.DataFrame(rows)


def position_response(
    forecasts: pl.DataFrame,
    plan: Plan,
    supply: SupplyConfig,
    state: pl.DataFrame,
) -> pl.DataFrame:
    """How the orders fall as the shelf fills, with everything else held still.

    An order-up-to policy should stop ordering once the position reaches the target,
    and this is the check that it does. It is not a simulation: each row re-runs the
    same single decision with a different starting stock, so there is no day-to-day
    dynamics and no waste in it.
    """
    median = quantile_column(POINT_QUANTILE)
    window_median = (
        forecasts.filter(pl.col("horizon") <= plan.coverage_days)
        .group_by("series_id")
        .agg(pl.col(median).sum().alias("window_median"))
    )
    rows = []
    for multiple in POSITION_MULTIPLES:
        shelf = (
            state.join(window_median, on="series_id", how="inner")
            .with_columns((pl.col("window_median") * multiple).alias("on_hand"))
            .drop("window_median")
        )
        table = orders(forecasts, plan, supply.costs, shelf)
        rows.append(
            {
                "on_hand_as_multiple_of_forecast": multiple,
                "mean_on_hand": as_float(table["on_hand"].mean() or 0.0),
                "mean_order_units": as_float(table["order_units"].mean() or 0.0),
                "share_ordering_nothing": as_float((table["order_units"] <= 0).mean() or 0.0),
                "mean_expected_units_expiring": as_float(
                    table["expected_units_expiring"].mean() or 0.0
                ),
            }
        )
    return pl.DataFrame(rows)


# The illustrated opening stock for the worked example, as a share of the forecast.
EXAMPLE_ON_HAND_MULTIPLE = 0.5


def worked_example(
    forecasts: pl.DataFrame,
    table: pl.DataFrame,
    plan: Plan,
    supply: SupplyConfig,
    state: pl.DataFrame,
    on_hand_multiple: float = EXAMPLE_ON_HAND_MULTIPLE,
) -> Recommendation:
    """Re-run one series through the scalar path, for an explanation to show.

    The series is the one whose order sits at the median of all the positive orders,
    so the example is typical by construction rather than chosen for looking good.

    Unlike the headline run, the example starts with a part-full shelf. On an empty
    one every step of the explanation except the rounding is a no-op, and the step
    that disappears — subtracting what the store already holds — is the one a manager
    most wants to see. The figure's caption says the stock is an illustration.
    """
    positive = table.filter(pl.col("order_units") > 0)
    if positive.is_empty():
        raise ValueError("no series ordered anything, so there is no example to show")
    target = as_float(positive["order_units"].median() or 0.0)
    chosen = int(
        positive.with_columns((pl.col("order_units") - target).abs().alias("_gap"))
        .sort("_gap", "series_id")
        .item(0, "series_id")
    )

    mine = forecasts.filter(pl.col("series_id") == chosen).sort("horizon")
    rows = mine.select([quantile_column(q) for q in QUANTILES]).rows()
    held = state.filter(pl.col("series_id") == chosen)
    origin: Date = mine.item(0, "origin")
    window_median = as_float(
        mine.filter(pl.col("horizon") <= plan.coverage_days)
        .select(pl.col(quantile_column(POINT_QUANTILE)).sum())
        .item()
    )
    return recommend(
        chosen,
        origin,
        [list(row) for row in rows],
        plan,
        supply.costs,
        on_hand=window_median * on_hand_multiple,
        mean_daily_demand=float(held.item(0, "mean_daily_demand")) if not held.is_empty() else 1.0,
    )


# -- figures -------------------------------------------------------------------


def _plot_ordering_quantile(supply: SupplyConfig, grid: pl.DataFrame, figures: Path) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    residual = np.linspace(0.0, 6.0, 300)
    quantile = np.array([ordering_quantile(float(value), supply.costs) for value in residual])
    ax.plot(residual, quantile * 100, color=charts.ACCENT, linewidth=2.2, zorder=3)

    top = QUANTILES[-1] * 100
    ax.axhline(top, color=charts.BAD, linewidth=1.2, linestyle="--", zorder=2)
    # Pinned to the left, where the curve is far below the line: on the right the
    # curve, the dots and this note all converge on the same few pixels.
    ax.text(
        0.12,
        top + 0.35,
        f"Top fitted quantile, {top:.0f}th. The curve asks for more than this past"
        f" {_clamp_crossing(supply):.1f} units and is served the {top:.0f}th instead.",
        ha="left",
        va="bottom",
        fontsize=8.5,
        color=charts.BAD,
    )

    # Profiles with the same lead time and coverage land on the same point, so they
    # are labelled together rather than written on top of each other.
    grouped: dict[tuple[float, float], list[str]] = {}
    for row in grid.sort("shelf_life_days").iter_rows(named=True):
        key = (float(row["residual_days"]), row["ordering_quantile_at_one_unit_a_day"] * 100)
        grouped.setdefault(key, []).append(
            f"{row['profile'].replace('_', ' ')}, {row['shelf_life_days']}-day life"
        )
    for (x, y), names in grouped.items():
        ax.scatter([x], [y], s=52, color=charts.INK, zorder=4)
        # The rightmost point has no room to its right; it labels leftwards instead.
        right_edge = x > 3.0
        ax.annotate(
            "\n".join(names),
            (x, y),
            textcoords="offset points",
            xytext=(-10 if right_edge else 10, -13 * len(names) - 2),
            ha="right" if right_edge else "left",
            fontsize=8.5,
            color=charts.MUTED,
        )

    ax.set_ylim(68, 97.5)
    ax.set_xlim(-0.15, 6.0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}%"))
    charts.titled(
        ax,
        "Shelf life decides how far to over-order: the 71st percentile for one-day stock, the 95th for week-long",
        "Demand still expected after the days this order covers (units)",
        "Percentile of forecast demand ordered up to",
        note=(
            "The newsvendor critical ratio Cu / (Cu + Co). A surplus unit with no selling time left is a"
            " write-off, so the policy orders cautiously; give it days to sell in and the only cost left is"
            " a night in the chiller, so it orders generously. Dots mark the four shelf-life profiles at a"
            " series selling one unit a day; only the 3-day profile is in use, the rest are what the"
            " dashboard's slider moves between. Costs are ratios, not currency: understock 1.0,"
            " overstock 0.05, waste 0.35."
        ),
        note_y=-0.09,
    )
    return charts.save(fig, figures / "reorder_ordering_quantile.png")


def _clamp_crossing(supply: SupplyConfig, top: float = QUANTILES[-1]) -> float:
    """Residual demand at which the critical ratio passes the top fitted quantile."""
    ceiling = supply.costs.understock / (supply.costs.understock + supply.costs.overstock)
    if ceiling <= top:
        return float("inf")
    # Solve Cu / (Cu + overstock + waste * exp(-d)) = top for d.
    risk = (
        supply.costs.understock * (1.0 - top) / top - supply.costs.overstock
    ) / supply.costs.waste
    return float(-np.log(max(risk, 1e-12)))


def _plot_waterfall(rec: Recommendation, figures: Path) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    steps = [
        ("Forecast demand\nover the window", rec.median_demand, charts.MUTED),
        (
            f"Ordered up to the\n{rec.service_level_pct:.0f}th percentile",
            rec.target_level,
            charts.ACCENT_LIGHT,
        ),
        ("Less stock already\non hand or on the way", rec.wanted, charts.WARN),
        ("Rounded up to\nwhole cases", rec.order_units, charts.ACCENT),
    ]
    positions = range(len(steps))
    ax.bar(
        list(positions),
        [value for _, value, _ in steps],
        color=[colour for _, _, colour in steps],
        width=0.62,
        zorder=3,
    )
    for index, (_, value, _) in enumerate(steps):
        ax.text(
            index,
            value + 0.04,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            color=charts.INK,
            fontweight="bold",
        )
    ax.set_xticks(list(positions))
    ax.set_xticklabels([label for label, _, _ in steps], fontsize=8.8)
    ax.set_ylim(0, max(value for _, value, _ in steps) * 1.22)
    charts.titled(
        ax,
        f"One order, start to finish: {rec.order_units:.2f} units for store-product {rec.series_id}",
        "Step in the calculation",
        "Units",
        note=(
            f"{rec.sentence()} Every recommendation carries these numbers, so the dashboard can show"
            " why a quantity is what it is rather than asking a manager to trust it. The opening stock"
            " is an illustration at half the forecast: the dataset records no inventory, so there is no"
            " real shelf to read. Phase 5 supplies one by simulating the days in order."
        ),
        note_y=-0.12,
    )
    return charts.save(fig, figures / "reorder_order_waterfall.png")


def _plot_orders(table: pl.DataFrame, figures: Path) -> Path:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), gridspec_kw={"width_ratios": [1.3, 1.0]})
    left, right = axes

    units = table["order_units"].to_numpy()
    median = float(np.median(units))
    # A long right tail from a few large stores squashes everything else into the
    # first bar, so the axis stops at the 99.5th percentile and the caption says how
    # many orders are past it rather than quietly dropping them.
    cutoff = float(np.quantile(units, 0.995))
    beyond = int((units > cutoff).sum())
    edges = np.arange(0.0, cutoff + 1.5, 1.0) - 0.5
    left.hist(units, bins=edges, color=charts.ACCENT, zorder=3)
    left.axvline(median, color=charts.INK, linewidth=1.3, linestyle="--", zorder=4)
    left.annotate(
        f"median {median:.0f} units",
        (median, left.get_ylim()[1]),
        textcoords="offset points",
        xytext=(8, -12),
        fontsize=8.5,
        color=charts.INK,
    )
    left.set_xlim(0, cutoff)
    left.yaxis.set_major_formatter(FuncFormatter(_thousands))
    charts.titled(
        left,
        f"Half of the orders are {median:.0f} units or fewer",
        "Units ordered for one day, one store-product",
        "Store-products",
        note=None,
    )

    counts = (
        table.group_by("binding_constraint")
        .agg(pl.len().alias("orders"))
        .with_columns((pl.col("orders") / table.height).alias("share"))
        .sort("share")
    )
    labels = [BINDING_LABELS.get(name, name) for name in counts["binding_constraint"]]
    colours = [BINDING_COLOURS.get(name, charts.MUTED) for name in counts["binding_constraint"]]
    bars = right.barh(
        labels, (counts["share"] * 100).to_list(), height=0.5, color=colours, zorder=3
    )
    for bar, share in zip(bars, counts["share"].to_list(), strict=True):
        right.text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{share * 100:.1f}%",
            va="center",
            fontsize=9.5,
            color=charts.INK,
            fontweight="bold",
        )
    right.set_xlim(0, 112)
    right.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}%"))
    charts.titled(
        right,
        "The case pack decides the quantity, not the forecast",
        "Share of the 50,000 orders each rule settled",
        "",
        note=None,
    )

    fig.text(
        0.0,
        -0.05,
        "Left: one day's orders across every store-product, from an empty shelf."
        f" {beyond:,} orders above {cutoff:.0f} units are off the right of the axis."
        " Right: the last rule to change each quantity. A case pack of 1.0 normalized unit is roughly a"
        " day of demand for the median series, so rounding up to a whole case moves almost every order"
        " and the newsvendor quantile is the smaller influence. That is an assumption from"
        " configs/supply.yaml, not a finding about groceries, and Phase 5 should sweep it.",
        ha="left",
        va="top",
        fontsize=9,
        color=charts.MUTED,
        wrap=True,
        transform=fig.transFigure,
    )
    fig.subplots_adjust(wspace=0.32)
    return charts.save(fig, figures / "reorder_binding_constraints.png")


def _thousands(value: float, _: object) -> str:
    if value >= 1000:
        return f"{value / 1000:.0f}k"
    return f"{value:.0f}"


# -- orchestration -------------------------------------------------------------


@dataclass
class ReorderRun:
    """What one `fresh reorder` produced."""

    split: str
    model: str
    facts: dict[str, object]
    made: dict[str, Path]


def _facts(
    split: str,
    model: str,
    forecasts: pl.DataFrame,
    table: pl.DataFrame,
    plan: Plan,
    supply: SupplyConfig,
    rec: Recommendation,
    response: pl.DataFrame,
) -> dict[str, object]:
    binding = (
        table.group_by("binding_constraint")
        .agg(pl.len().alias("orders"))
        .with_columns((pl.col("orders") / table.height).alias("share"))
    )
    shares = {
        str(row["binding_constraint"]): float(row["share"])
        for row in binding.iter_rows(named=True)
    }
    top = QUANTILES[-1]
    return {
        "split": split,
        "model": model,
        "origin": str(table.item(0, "origin")),
        "series": table.height,
        "plan": {
            "shelf_life_days": plan.shelf_life_days,
            "lead_time_days": plan.lead_time_days,
            "review_period_days": plan.review_period_days,
            "protection_days": plan.protection_days,
            "coverage_days": plan.coverage_days,
            "residual_days": plan.residual_days,
            "case_pack": plan.case_pack,
            "min_order_qty": plan.min_order_qty,
            "max_order_demand_multiple": plan.max_order_demand_multiple,
        },
        "costs": {
            "understock": supply.costs.understock,
            "overstock": supply.costs.overstock,
            "waste": supply.costs.waste,
            "critical_ratio_at_certain_waste": supply.costs.critical_ratio(1.0),
            "critical_ratio_at_no_waste_risk": supply.costs.critical_ratio(0.0),
        },
        "ordering_quantile": {
            "min": as_float(table["target_quantile"].min() or 0.0),
            "median": as_float(table["target_quantile"].median() or 0.0),
            "max": as_float(table["target_quantile"].max() or 0.0),
            "share_above_top_fitted_quantile": as_float(
                (table["target_quantile"] > top).mean() or 0.0
            ),
        },
        "forecast_quantile_crossings_repaired": crossing_share(forecasts),
        "orders": {
            "mean_units": as_float(table["order_units"].mean() or 0.0),
            "median_units": as_float(table["order_units"].median() or 0.0),
            "total_units": as_float(table["order_units"].sum() or 0.0),
            "share_ordering_nothing": as_float((table["order_units"] <= 0).mean() or 0.0),
            "mean_target_level": as_float(table["target_level"].mean() or 0.0),
            "mean_forecast_median": as_float(table["median_demand"].mean() or 0.0),
            "mean_expected_units_expiring": as_float(
                table["expected_units_expiring"].mean() or 0.0
            ),
        },
        "binding_constraint_share": shares,
        "position_response": response.to_dicts(),
        "worked_example": {
            "series_id": rec.series_id,
            "order_units": rec.order_units,
            "target_quantile": rec.target_quantile,
            "target_level": rec.target_level,
            "median_demand": rec.median_demand,
            "wanted": rec.wanted,
            "binding_constraint": rec.binding_constraint,
            "sentence": rec.sentence(),
        },
    }


def run(
    split: str = "eval",
    model: str = DEFAULT_MODEL,
    config: DataConfig | None = None,
    supply: SupplyConfig | None = None,
) -> ReorderRun:
    """Run the policy over one forecast set and write the tables and figures.

    The shelf starts empty and nothing is in transit. That is a declared assumption,
    not a realistic position: the dataset carries no inventory, and a warm start
    invented here would set the fill rate and the waste that Phase 5 is supposed to
    measure. Every order below is therefore a first order into an empty store.
    """
    config = config or data_config()
    supply = supply or supply_config()
    charts.apply_style()
    tables = config.paths.reports / "tables"
    figures = config.paths.reports / "figures"
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)

    forecasts = load_forecasts(split, model, config)
    plan = plan_for(None, supply)
    state = mean_daily_demand(split, config)
    table = orders(forecasts, plan, supply.costs, state)
    log.info(
        "orders built",
        split=split,
        model=model,
        series=table.height,
        coverage_days=plan.coverage_days,
    )

    made: dict[str, Path] = {}
    grid = policy_grid(supply)
    grid.write_csv(tables / "reorder_policy_by_profile.csv")
    made["policy_grid"] = tables / "reorder_policy_by_profile.csv"

    response = position_response(forecasts, plan, supply, state)
    response.write_csv(tables / f"reorder_position_response_{split}.csv")
    made["position_response"] = tables / f"reorder_position_response_{split}.csv"

    summary = (
        table.group_by("binding_constraint")
        .agg(
            pl.len().alias("orders"),
            pl.col("order_units").mean().alias("mean_units"),
            pl.col("wanted").mean().alias("mean_wanted"),
            pl.col("target_quantile").mean().alias("mean_target_quantile"),
        )
        .sort("orders", descending=True)
    )
    summary.write_csv(tables / f"reorder_summary_{split}.csv")
    made["summary"] = tables / f"reorder_summary_{split}.csv"

    # A readable slice for the README and the dashboard, rather than 50,000 rows.
    # Sorted, because polars does not promise an order out of a group_by and an
    # unsorted head rewrites this file with different series on an identical run.
    table.sort("series_id").head(25).write_csv(tables / f"reorder_examples_{split}.csv")
    made["examples"] = tables / f"reorder_examples_{split}.csv"

    rec = worked_example(forecasts, table, plan, supply, state)
    made["ordering_quantile"] = _plot_ordering_quantile(supply, grid, figures)
    made["waterfall"] = _plot_waterfall(rec, figures)
    made["binding"] = _plot_orders(table, figures)

    facts = _facts(split, model, forecasts, table, plan, supply, rec, response)
    made["facts"] = tables / f"reorder_facts_{split}.json"
    made["facts"].write_text(json.dumps(facts, indent=2, default=str))
    log.info("reorder complete", split=split, figures=3, orders=table.height)
    return ReorderRun(split=split, model=model, facts=facts, made=made)


def recommendation_for(
    series_id: int,
    split: str = "eval",
    model: str = DEFAULT_MODEL,
    config: DataConfig | None = None,
    supply: SupplyConfig | None = None,
) -> Recommendation:
    """One series' recommendation, for the CLI and later the API.

    Kept here rather than in the engine so the engine stays free of file paths.
    """
    config = config or data_config()
    supply = supply or supply_config()
    forecasts = load_forecasts(split, model, config).filter(pl.col("series_id") == series_id)
    if forecasts.is_empty():
        raise ValueError(f"series {series_id} is not in the {split} forecasts")
    plan = plan_for(None, supply)
    rows = forecasts.sort("horizon").select([quantile_column(q) for q in QUANTILES]).rows()
    mean_demand = (
        mean_daily_demand(split, config)
        .filter(pl.col("series_id") == series_id)
        .select("mean_daily_demand")
    )
    return recommend(
        series_id,
        forecasts.item(0, "origin"),
        [list(row) for row in rows],
        plan,
        supply.costs,
        mean_daily_demand=float(mean_demand.item()) if not mean_demand.is_empty() else 1.0,
    )


__all__ = [
    "DEFAULT_MODEL",
    "ReorderRun",
    "load_forecasts",
    "mean_daily_demand",
    "policy_grid",
    "position_response",
    "quantile_from_grid",
    "recommendation_for",
    "run",
    "worked_example",
]
