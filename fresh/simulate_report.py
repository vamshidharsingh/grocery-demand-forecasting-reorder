"""The proof: four ordering policies, one shelf, one week, priced.

This is the phase the project exists for. Everything before it produces a number
that is better by some statistical measure; this one asks whether the better number
is worth anything, by running each policy's orders through the same shelf against
the same demand and counting what went wrong in the only two ways a grocer cares
about — an empty shelf and a bin.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import date as Date
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib.ticker import FuncFormatter

from fresh import charts, logs
from fresh.config import CostConfig, DataConfig, SupplyConfig, data_config, supply_config
from fresh.recover import as_float
from fresh.recover_report import scan_recovered
from fresh.reorder import Plan, plan_for
from fresh.reorder_report import demand_split, load_forecasts
from fresh.simulate import (
    DEFAULT_POLICIES,
    LAST_WEEK,
    MEAN_PLUS_SAFETY,
    NEWSVENDOR_RAW,
    NEWSVENDOR_RECOVERED,
    POLICY_LABELS,
    SWEEPS,
    TRUSTED_QUANTILE_FLOOR,
    WEEK,
    Outcome,
    Stream,
    run_policy,
    run_with_targets,
    sweep,
    targets_for,
    usable_days,
)

log = logs.get("simulate_report")

# Case packs the sensitivity runs over. Phase 4 found the shipped pack of 1.0
# settles 94.1% of orders on its own, so a policy comparison at that pack alone
# would be partly a comparison of rounding. ADR 0008 asked for this sweep.
CASE_PACKS = (0.1, 0.25, 0.5, 1.0, 2.0)

# Fill rates the policies are compared at, holding the service a shopper sees fixed.
FILL_GRID = (0.95, 0.96, 0.97, 0.98, 0.985, 0.99)

POLICY_COLOURS = {
    LAST_WEEK: charts.MUTED,
    MEAN_PLUS_SAFETY: charts.WARN,
    NEWSVENDOR_RAW: "#1d4ed8",
    NEWSVENDOR_RECOVERED: charts.ACCENT,
}
POLICY_ORDER = (LAST_WEEK, MEAN_PLUS_SAFETY, NEWSVENDOR_RAW, NEWSVENDOR_RECOVERED)


def build_stream(
    split: str,
    models: tuple[str, ...],
    config: DataConfig,
    plan: Plan | None = None,
) -> Stream:
    """Everything a policy needs: the demand it faces and what it can see beforehand.

    The demand is recovered demand. Simulating against recorded sales would score
    every policy against a target that stockouts already pushed down, and would
    reward a policy for causing the censoring it is then graded on.

    `split` names a forecast set rather than a data split, so it can be `eval` or a
    rolling-origin fold. The days simulated come from the forecast's own `date`
    column: a fold's week sits in the middle of the training split, so taking the
    first days of the recovered data would simulate March against a June forecast.
    """
    plan = plan or plan_for(None)
    forecasts = {model: load_forecasts(split, model, config) for model in models}
    any_forecast = next(iter(forecasts.values()))
    index = sorted(set(any_forecast["series_id"].to_list()))
    source = demand_split(split, config)

    # One forecast origin supports only so many daily decisions before its window
    # runs off the end of the horizon, so the simulated week stops there rather than
    # making a decision on a short window, which would change the service level.
    dates = sorted(set(any_forecast["date"].to_list()))[: usable_days(plan)]
    first = min(dates)
    actual = (
        scan_recovered(source, config)
        .select("series_id", "date", "demand_recovered", "sale_recorded")
        .filter(pl.col("date").is_in(dates))
        .collect()
        .filter(pl.col("series_id").is_in(index))
    )
    demand = _matrix(actual, index, dates, "demand_recovered")

    # The baseline reads its own till receipts from a week before each day, which
    # for the evaluation week falls in the tail of the training split and for a fold
    # falls earlier in the same split. Either way it stops at the day the week opens,
    # so the days being simulated are counted once.
    earlier = (
        scan_recovered(_history_split(source, config), config)
        .select("series_id", "date", "sale_recorded")
        .filter((pl.col("date") >= first - WEEK) & (pl.col("date") < first))
        .collect()
        .filter(pl.col("series_id").is_in(index))
    )
    history = pl.concat([earlier, actual.select("series_id", "date", "sale_recorded")])

    # The order cap and the safety-stock policy both read this, so it must not see
    # the week being simulated. For the evaluation week that is every training day;
    # for a fold it is the training days before the fold's origin.
    mean_daily = (
        scan_recovered(_history_split(source, config), config)
        .filter(pl.col("date") < first)
        .group_by("series_id")
        .agg(pl.col("demand_recovered").mean().alias("mean"))
        .collect()
    )
    log.info("stream built", split=split, source=source, series=len(index), days=len(dates))
    return Stream(
        index=index,
        dates=dates,
        demand=demand,
        mean_daily_demand=_align(mean_daily, index, "mean", fill=1.0),
        history=history,
        forecasts=forecasts,
    )


def _history_split(split: str, config: DataConfig) -> str:
    """The split holding the days before this one. Only the eval week has a past."""
    names = list(config.source.files)
    return names[0] if split != names[0] else split


def _matrix(frame: pl.DataFrame, index: list[int], dates: list[Date], column: str) -> np.ndarray:
    wide = (
        frame.pivot(on="date", index="series_id", values=column, aggregate_function="first")
        .join(pl.DataFrame({"series_id": index}), on="series_id", how="right")
        .sort("series_id")
        .fill_null(0.0)
    )
    return wide.select([str(day) for day in dates]).to_numpy().astype(np.float64)


def _align(frame: pl.DataFrame, index: list[int], column: str, fill: float) -> np.ndarray:
    joined = (
        pl.DataFrame({"series_id": index})
        .join(frame, on="series_id", how="left")
        .sort("series_id")
        .with_columns(pl.col(column).fill_null(fill))
    )
    return joined[column].to_numpy().astype(np.float64)


# -- running everything --------------------------------------------------------


def headline(stream: Stream, plan: Plan, supply: SupplyConfig) -> list[Outcome]:
    """Each policy once, at the setting the project would actually ship."""
    return [run_policy(policy, stream, plan, supply) for policy in DEFAULT_POLICIES]


def curves(stream: Stream, plan: Plan, supply: SupplyConfig) -> list[Outcome]:
    """Each policy across its own dial, which is what the trade-off curve plots."""
    out: list[Outcome] = []
    for policy in DEFAULT_POLICIES:
        out.extend(sweep(policy, stream, plan, supply))
        log.info("swept", policy=policy.name, points=len(SWEEPS[policy.name]))
    return out


def case_pack_sensitivity(
    stream: Stream,
    plan: Plan,
    supply: SupplyConfig,
    packs: tuple[float, ...] = CASE_PACKS,
) -> list[Outcome]:
    """The same policies at different case packs, re-using one set of target levels.

    The level to order up to does not depend on the pack, so the expensive half of
    the work is done once per policy and the shelf is re-run for each pack.
    """
    out: list[Outcome] = []
    for policy in DEFAULT_POLICIES:
        seed, targets = targets_for(policy, stream, plan, supply.costs)
        for pack in packs:
            outcome = run_with_targets(
                policy, stream, replace(plan, case_pack=pack), seed, targets, setting=pack
            )
            out.append(outcome)
    return out


def matched_fill_rates(curve: list[Outcome], grid: tuple[float, ...]) -> pl.DataFrame:
    """Waste for each policy at the same fill rate, read off its own curve.

    Comparing policies at a common setting compares two things at once: the forecast
    and how hard the dial was turned. Comparing them at a common fill rate holds the
    service the shopper sees fixed and asks what it cost to deliver, which is the
    question the forecast is actually answering.
    """
    rows = []
    for name in POLICY_ORDER:
        points = sorted(
            (o for o in curve if o.policy == name), key=lambda outcome: outcome.fill_rate
        )
        if not points:
            continue
        fills = np.array([o.fill_rate for o in points])
        wastes = np.array([o.waste_rate for o in points])
        for target in grid:
            inside = fills.min() <= target <= fills.max()
            rows.append(
                {
                    "policy": name,
                    "label": POLICY_LABELS[name],
                    "fill_rate": target,
                    # Nothing is extrapolated: a policy that cannot reach a fill rate
                    # within its own dial gets no number at it.
                    "waste_rate": float(np.interp(target, fills, wastes)) if inside else None,
                }
            )
    return pl.DataFrame(rows)


# -- figures -------------------------------------------------------------------


def _percent(value: float, _: object) -> str:
    return f"{value:.0f}%"


def figure_path(figures: Path, stem: str, split: str) -> Path:
    """Where one figure goes for one forecast set.

    The evaluation week's figures keep their bare names because the README links to
    them; a fold's are suffixed so simulating one cannot quietly overwrite the
    figures the README is showing.
    """
    suffix = "" if split == "eval" else f"_{split}"
    return figures / f"{stem}{suffix}.png"


def _plot_tradeoff(
    curve: list[Outcome],
    default: list[Outcome],
    supply: SupplyConfig,
    figures: Path,
    split: str,
) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    defaults = {outcome.policy: outcome for outcome in default}
    # The rule of thumb runs down to a 72% fill rate, which would squash every
    # forecast policy against the right edge. The decision a grocer is choosing
    # between lives in the top of the range, so the axis starts where it does.
    floor = 89.0
    hidden = sum(1 for outcome in curve if outcome.fill_rate * 100 < floor)

    for name in POLICY_ORDER:
        points = sorted(
            (o for o in curve if o.policy == name), key=lambda outcome: outcome.fill_rate
        )
        if not points:
            continue
        ax.plot(
            [o.fill_rate * 100 for o in points],
            [o.waste_rate * 100 for o in points],
            color=POLICY_COLOURS[name],
            linewidth=2.0,
            marker="o",
            markersize=4.0,
            label=points[0].label,
            zorder=3,
        )
        here = defaults.get(name)
        if here is not None:
            ax.scatter(
                [here.fill_rate * 100],
                [here.waste_rate * 100],
                s=130,
                facecolor="white",
                edgecolor=POLICY_COLOURS[name],
                linewidth=2.4,
                zorder=5,
            )

    ax.set_xlim(floor, 100.3)
    ax.set_ylim(0, 13)
    ax.xaxis.set_major_formatter(FuncFormatter(_percent))
    ax.yaxis.set_major_formatter(FuncFormatter(_percent))
    ax.legend(loc="upper left", title="Ordering policy", framealpha=0.95)

    comparison = _matched_sentence(curve)
    charts.titled(
        ax,
        "Down and to the right is better: more demand met, less thrown away",
        "Fill rate — share of demand met from the shelf",
        "Waste — share of deliveries thrown away at expiry",
        note=(
            f"{comparison} Each line is one policy walked across its own service-level dial and the"
            " hollow ring marks where it would ship; a policy is only as good as the curve it sits on,"
            f" not the ring. {hidden} points below {floor:.0f}% fill are off the left of the axis. All"
            " four face the same 50,000 store-products over the same five days and the same demand, so"
            " the only difference is the quantity ordered. Demand here is recovered demand, which the"
            " Phase 2 masking test put at 26.8% error against known truth."
        ),
        note_y=-0.1,
    )
    return charts.save(fig, figure_path(figures, "simulation_waste_against_fill_rate", split))


def _matched_sentence(curve: list[Outcome]) -> str:
    """The headline read off the curve, in the numbers this run actually produced."""
    matched = matched_fill_rates(curve, (0.97,)).filter(pl.col("waste_rate").is_not_null())
    rule = matched.filter(pl.col("policy") == LAST_WEEK)
    rest = matched.filter(pl.col("policy") != LAST_WEEK).sort("waste_rate")
    if rule.is_empty() or rest.is_empty():
        return ""
    worst = as_float(rule["waste_rate"].first()) * 100
    best = as_float(rest["waste_rate"].first()) * 100
    return (
        f"At the same 97% fill rate, a forecast throws away {best:.1f}% of deliveries where ordering"
        f" last week's sales throws away {worst:.1f}%."
    )


def _plot_cost(default: list[Outcome], supply: SupplyConfig, figures: Path, split: str) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ordered = [o for name in POLICY_ORDER for o in default if o.policy == name]
    labels = [o.label.replace(" ", "\n", 1) for o in ordered]
    costs = supply.costs
    parts = (
        (
            "Demand lost to an empty shelf",
            [costs.understock * o.lost for o in ordered],
            charts.BAD,
        ),
        ("Stock thrown away at expiry", [costs.waste * o.wasted for o in ordered], charts.WARN),
        (
            "Stock held overnight",
            [costs.overstock * o.stock_days for o in ordered],
            charts.ACCENT_LIGHT,
        ),
    )
    demand = ordered[0].demand
    bottom = np.zeros(len(ordered))
    for label, values, colour in parts:
        share = np.array(values) / demand
        ax.bar(labels, share, bottom=bottom, color=colour, label=label, width=0.58, zorder=3)
        bottom += share

    cheapest = ordered[int(np.argmin(bottom))]
    for position, total in enumerate(bottom):
        ax.text(
            position,
            total + 0.004,
            f"{total:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=charts.INK,
        )
    ax.set_ylim(0, max(bottom) * 1.32)
    ax.legend(loc="upper center", ncol=3, fontsize=8.5, frameon=False)
    charts.titled(
        ax,
        (
            f"At the service level the costs pick, {cheapest.label.lower()} is cheapest,"
            f" at {min(bottom):.3f} per unit of demand"
        ),
        "Ordering policy",
        "Relative cost per unit of demand",
        note=(
            "Costs are ratios, not currency: a lost unit of demand costs 1.0, a unit thrown away 0.35,"
            " and a unit held overnight 0.05 a night. Sales in this dataset are multiplied by an"
            " undisclosed coefficient, so there is no honest way to attach money. This is one point on"
            " each curve, not a verdict on the forecast behind it: the recorded-sales model wins here by"
            " under-forecasting, which happens to offset a service level set too high for all four."
        ),
        note_y=-0.135,
    )
    return charts.save(fig, figure_path(figures, "simulation_cost_breakdown", split))


def _plot_case_packs(
    sensitivity: list[Outcome], supply: SupplyConfig, figures: Path, split: str
) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for name in POLICY_ORDER:
        points = sorted((o for o in sensitivity if o.policy == name), key=lambda o: o.setting)
        if not points:
            continue
        ax.plot(
            [o.setting for o in points],
            [o.cost_per_unit_demand(supply.costs) for o in points],
            color=POLICY_COLOURS[name],
            linewidth=2.0,
            marker="o",
            markersize=4.5,
            label=points[0].label,
            zorder=3,
        )
    ax.set_xscale("log")
    ax.set_xticks(list(CASE_PACKS))
    ax.get_xaxis().set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.axvline(1.0, color=charts.MUTED, linestyle="--", linewidth=1.1, zorder=2)
    top = ax.get_ylim()[1]
    ax.annotate(
        "pack used\neverywhere else",
        (1.0, top),
        textcoords="offset points",
        xytext=(8, -26),
        fontsize=8.5,
        color=charts.MUTED,
    )
    ax.legend(loc="upper left", title="Ordering policy", fontsize=9)
    at_pack = {
        pack: [o for o in sensitivity if o.setting == pack and o.policy != LAST_WEEK]
        for pack in (1.0, 2.0)
    }
    spread = max(o.cost_per_unit_demand(supply.costs) for o in at_pack[1.0]) - min(
        o.cost_per_unit_demand(supply.costs) for o in at_pack[1.0]
    )
    doubling = [
        next(o.cost_per_unit_demand(supply.costs) for o in at_pack[2.0] if o.policy == best.policy)
        - best.cost_per_unit_demand(supply.costs)
        for best in at_pack[1.0]
    ]
    charts.titled(
        ax,
        "The case pack moves cost about as much as the choice of policy does",
        "Case pack — the smallest quantity that can be ordered (normalized units)",
        "Relative cost per unit of demand",
        note=(
            "Phase 4 found the shipped pack of 1.0 settles 94.1% of order quantities by itself, so a"
            " comparison at that pack alone is partly a comparison of rounding. Doubling the pack to 2.0"
            f" costs the forecast policies {min(doubling):.3f} to {max(doubling):.3f} per unit, against"
            f" a {spread:.3f} spread between the best and worst of them at the shipped pack. Ordering"
            " last week's sales moves the other way, because rounding up offsets how far it"
            " under-orders. The pack is an assumption in configs/supply.yaml, not a measurement."
        ),
        note_y=-0.135,
    )
    return charts.save(fig, figure_path(figures, "simulation_case_pack_sensitivity", split))


# -- orchestration -------------------------------------------------------------


@dataclass
class SimulationRun:
    split: str
    facts: dict[str, object]
    made: dict[str, Path]


def _table(outcomes: list[Outcome], supply: SupplyConfig) -> pl.DataFrame:
    return pl.DataFrame([outcome.row(supply.costs) for outcome in outcomes])


def _facts(
    split: str,
    stream: Stream,
    plan: Plan,
    supply: SupplyConfig,
    default: list[Outcome],
    sensitivity: list[Outcome],
    curve: list[Outcome],
    matched: pl.DataFrame,
) -> dict[str, object]:
    costs = supply.costs
    by_name = {outcome.policy: outcome for outcome in default}
    baseline = by_name[LAST_WEEK]
    best = by_name[NEWSVENDOR_RECOVERED]
    raw = by_name[NEWSVENDOR_RAW]

    def saving(against: Outcome) -> float:
        reference = against.cost(costs)
        return (reference - best.cost(costs)) / reference if reference else 0.0

    return {
        "split": split,
        "series": len(stream.index),
        "days": stream.days,
        "first_day": str(min(stream.dates)),
        "last_day": str(max(stream.dates)),
        "total_demand_units": float(stream.demand.sum()),
        "plan": {
            "shelf_life_days": plan.shelf_life_days,
            "lead_time_days": plan.lead_time_days,
            "case_pack": plan.case_pack,
        },
        "policies": {outcome.policy: outcome.row(costs) for outcome in default},
        "headline": {
            "best_policy": best.policy,
            "cost_saving_against_last_week": saving(baseline),
            "cost_saving_against_recorded_sales_model": saving(raw),
            "fill_rate_gain_against_last_week": best.fill_rate - baseline.fill_rate,
            "waste_change_against_last_week": best.waste_rate - baseline.waste_rate,
        },
        "case_pack_sensitivity": {
            policy: {
                f"{outcome.setting:g}": outcome.cost_per_unit_demand(costs)
                for outcome in sensitivity
                if outcome.policy == policy
            }
            for policy in POLICY_ORDER
        },
        "cheapest_setting": {policy: _cheapest(curve, policy, costs) for policy in POLICY_ORDER},
        "waste_at_matched_fill_rate": {
            policy: {
                f"{row['fill_rate']:g}": row["waste_rate"]
                for row in matched.filter(pl.col("policy") == policy).iter_rows(named=True)
            }
            for policy in POLICY_ORDER
        },
        "trusted_quantile_floor": TRUSTED_QUANTILE_FLOOR,
    }


def _cheapest(curve: list[Outcome], policy: str, costs: CostConfig) -> dict[str, float]:
    """The cheapest point on one policy's dial, and whether the sweep bracketed it."""
    points = sorted((o for o in curve if o.policy == policy), key=lambda o: o.setting)
    best = min(points, key=lambda o: o.cost_per_unit_demand(costs))
    return {
        "setting": best.setting,
        "fill_rate": best.fill_rate,
        "waste_rate": best.waste_rate,
        "cost_per_unit_demand": best.cost_per_unit_demand(costs),
        "at_edge_of_sweep": best is points[0] or best is points[-1],
    }


def run(
    split: str = "eval",
    config: DataConfig | None = None,
    supply: SupplyConfig | None = None,
) -> SimulationRun:
    """Simulate every policy, sweep them, and write the tables and figures."""
    config = config or data_config()
    supply = supply or supply_config()
    charts.apply_style()
    tables = config.paths.reports / "tables"
    figures = config.paths.reports / "figures"
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)

    models = tuple(
        sorted({policy.model for policy in DEFAULT_POLICIES if policy.model is not None})
    )
    plan = plan_for(None, supply)
    stream = build_stream(split, models, config, plan)

    default = headline(stream, plan, supply)
    for outcome in default:
        log.info(
            "policy simulated",
            policy=outcome.policy,
            fill_rate=outcome.fill_rate,
            waste_rate=outcome.waste_rate,
            cost=outcome.cost_per_unit_demand(supply.costs),
        )
    curve = curves(stream, plan, supply)
    sensitivity = case_pack_sensitivity(stream, plan, supply)

    made: dict[str, Path] = {}
    for name, outcomes in (
        ("policies", default),
        ("sweep", curve),
        ("case_packs", sensitivity),
    ):
        path = tables / f"simulation_{name}_{split}.csv"
        _table(outcomes, supply).write_csv(path)
        made[name] = path

    matched = matched_fill_rates(curve, FILL_GRID)
    matched.write_csv(tables / f"simulation_matched_fill_{split}.csv")
    made["matched_fill"] = tables / f"simulation_matched_fill_{split}.csv"

    made["tradeoff"] = _plot_tradeoff(curve, default, supply, figures, split)
    made["cost"] = _plot_cost(default, supply, figures, split)
    made["case_pack"] = _plot_case_packs(sensitivity, supply, figures, split)

    facts = _facts(split, stream, plan, supply, default, sensitivity, curve, matched)
    made["facts"] = tables / f"simulation_facts_{split}.json"
    made["facts"].write_text(json.dumps(facts, indent=2, default=str))
    log.info("simulation complete", split=split, policies=len(default), points=len(curve))
    return SimulationRun(split=split, facts=facts, made=made)


__all__ = [
    "CASE_PACKS",
    "SimulationRun",
    "as_float",
    "build_stream",
    "case_pack_sensitivity",
    "curves",
    "demand_split",
    "headline",
    "run",
]
