"""Running the shelf day by day, so the forecast can be priced instead of scored.

Phases 3 and 4 produce accuracy and quantities. Neither says whether the work was
worth doing, because the two errors a grocer can make do not cost the same and no
accuracy metric knows that. This is the phase that answers it: four ordering
policies drive the same shelf over the same seven days against the same demand, and
what separates them is money.

**The demand is recovered demand, not recorded sales.** Simulating against sales
would grade every policy against a number that stockouts already pushed down, and a
policy that orders too little would look good for causing the very censoring it is
scored on. Phase 2 measured the recovery it uses here at 26.8% error against known
truth on masked days; it is an estimate, and it is the only honest target available.

The shelf is a fixed-width array rather than a list of batches. Every series shares
one shelf life, so a batch can be addressed by the days of life it has left, and the
whole 50,000-series week runs as about forty numpy operations. `reorder.Inventory`
is the readable implementation of the same rules, and a test runs the two against
each other on random demand rather than trusting that they agree.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date as Date
from datetime import timedelta

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fresh import logs
from fresh.config import CostConfig, SupplyConfig
from fresh.metrics import POINT_QUANTILE, quantile_column
from fresh.reorder import MAX_HORIZON, Plan, orders

log = logs.get("simulate")

Floats = NDArray[np.float64]

# The policies, in the order they are reported. The first is what a small store
# actually does, and everything else has to beat it to have been worth building.
LAST_WEEK = "last_week"
MEAN_PLUS_SAFETY = "mean_plus_safety"
NEWSVENDOR_RAW = "newsvendor_raw"
NEWSVENDOR_RECOVERED = "newsvendor_recovered"

# A week back, for the baseline that orders what the same weekday sold last time.
WEEK = timedelta(days=7)

POLICY_LABELS = {
    LAST_WEEK: "Order last week's sales",
    MEAN_PLUS_SAFETY: "Average forecast plus safety stock",
    NEWSVENDOR_RAW: "Newsvendor on recorded sales",
    NEWSVENDOR_RECOVERED: "Newsvendor on recovered demand",
}


@dataclass(frozen=True)
class Policy:
    """One way of choosing the level to order up to.

    Every policy goes through the same supply rules and the same shelf, so the only
    thing that differs between them is this level. That is the point: a difference
    in the results is a difference in the ordering decision, not in the simulation.
    """

    name: str
    model: str | None = None
    # Newsvendor policies: the quantile to order to, or None to let the costs choose.
    service_level: float | None = None
    # Average-forecast policy: days of mean demand held as safety stock.
    safety_days: float = 1.0
    # Last-week policy: what to multiply last week's sales by.
    multiplier: float = 1.0

    @property
    def label(self) -> str:
        return POLICY_LABELS.get(self.name, self.name)

    def at(self, setting: float) -> Policy:
        """The same policy at a different point on its own service-level dial.

        Each policy has a different knob, so a single number means a different thing
        to each of them. The curve they are all plotted on is fill rate against
        waste, which is comparable; the setting that produced a point is not.
        """
        if self.name in (NEWSVENDOR_RAW, NEWSVENDOR_RECOVERED):
            return replace(self, service_level=setting)
        if self.name == MEAN_PLUS_SAFETY:
            return replace(self, safety_days=setting)
        return replace(self, multiplier=setting)


DEFAULT_POLICIES = (
    Policy(LAST_WEEK),
    Policy(MEAN_PLUS_SAFETY, model="lgbm_recovered_conformal"),
    Policy(NEWSVENDOR_RAW, model="lgbm_raw_conformal"),
    Policy(NEWSVENDOR_RECOVERED, model="lgbm_recovered_conformal"),
)

# What each policy's dial is swept across for the waste-against-fill-rate curve.
# The ranges reach low enough to bracket each policy's cheapest point rather than
# stopping at it: a minimum sitting on the edge of a sweep is a fact about the sweep.
# A negative safety stock means deliberately ordering below the median forecast, and
# a newsvendor quantile below 0.5 reads between the 10th and 50th percentiles, which
# Phase 3 found badly calibrated. Both are kept for the shape of the curve and are
# flagged rather than quietly used.
SWEEPS: dict[str, tuple[float, ...]] = {
    LAST_WEEK: (0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5),
    MEAN_PLUS_SAFETY: (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0),
    NEWSVENDOR_RAW: (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
    NEWSVENDOR_RECOVERED: (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
}

# Below this quantile the read lands between the 10th and 50th percentiles, where
# Phase 3 measured the calibration as poor and could not fix it with an offset.
TRUSTED_QUANTILE_FLOOR = 0.5


# --------------------------------------------------------------------------------
# The shelf
# --------------------------------------------------------------------------------


@dataclass
class Outcome:
    """What one policy did over the simulated week, per series and in total."""

    policy: str
    setting: float
    days: int
    series: int
    demand: float
    sold: float
    lost: float
    received: float
    wasted: float
    stock_days: float
    ordered_days: float

    @property
    def label(self) -> str:
        return POLICY_LABELS.get(self.policy, self.policy)

    @property
    def fill_rate(self) -> float:
        return self.sold / self.demand if self.demand else 1.0

    @property
    def lost_rate(self) -> float:
        return self.lost / self.demand if self.demand else 0.0

    @property
    def waste_rate(self) -> float:
        """Waste as a share of what was delivered, which is how a grocer counts it."""
        return self.wasted / self.received if self.received else 0.0

    @property
    def mean_stock(self) -> float:
        return self.stock_days / (self.days * self.series) if self.days * self.series else 0.0

    def cost(self, costs: CostConfig) -> float:
        """Relative cost, in the same units the critical ratio is built from.

        A lost unit of demand costs `understock`, a unit held overnight costs
        `overstock` for each night it is held, and a unit thrown away costs `waste`.
        There is no currency here and there cannot be: sales are multiplied by an
        undisclosed coefficient, so only ratios survive.
        """
        return (
            costs.understock * self.lost
            + costs.overstock * self.stock_days
            + costs.waste * self.wasted
        )

    def cost_per_unit_demand(self, costs: CostConfig) -> float:
        return self.cost(costs) / self.demand if self.demand else 0.0

    def row(self, costs: CostConfig) -> dict[str, object]:
        return {
            "policy": self.policy,
            "label": POLICY_LABELS.get(self.policy, self.policy),
            "setting": self.setting,
            "series": self.series,
            "days": self.days,
            "demand_units": self.demand,
            "sold_units": self.sold,
            "lost_units": self.lost,
            "received_units": self.received,
            "wasted_units": self.wasted,
            "fill_rate": self.fill_rate,
            "lost_rate": self.lost_rate,
            "waste_rate": self.waste_rate,
            "mean_stock_units": self.mean_stock,
            "relative_cost": self.cost(costs),
            "cost_per_unit_demand": self.cost_per_unit_demand(costs),
        }


def _sell(shelf: Floats, demand: Floats) -> Floats:
    """Meet demand from the stock closest to expiry first, in place."""
    remaining = demand.copy()
    sold = np.zeros_like(demand)
    for age in range(shelf.shape[1]):
        take = np.minimum(shelf[:, age], remaining)
        shelf[:, age] -= take
        sold += take
        remaining -= take
    return sold


def run_shelf(
    targets: Floats,
    demand: Floats,
    plan: Plan,
    mean_daily_demand: Floats,
    seed_target: Floats,
) -> dict[str, Floats]:
    """Drive the shelf through the week and return what happened, per series.

    `targets[:, d]` is the level to order up to in the decision taken at the end of
    demand day `d`. `seed_target` is the decision taken the day before the week
    starts, whose delivery is what the shelf opens with — the order Phase 4 already
    makes at the evaluation origin, so the first day is not an artificial stockout
    and nothing has to be invented to warm the shelf up.

    A day runs in the order a store does: deliveries land, the day sells, what is
    past its date is thrown out, and the order goes in last.
    """
    series, days = demand.shape
    shelf = np.zeros((series, plan.shelf_life_days), dtype=np.float64)
    pipeline = np.zeros((series, max(plan.lead_time_days, 1)), dtype=np.float64)

    totals = {
        name: np.zeros(series, dtype=np.float64)
        for name in ("sold", "lost", "received", "wasted", "stock_days", "ordered")
    }
    pipeline[:, -1] = _order(seed_target, np.zeros(series), plan, mean_daily_demand)
    totals["ordered"] += pipeline[:, -1]

    for day in range(days):
        arriving = pipeline[:, 0].copy()
        pipeline = np.concatenate([pipeline[:, 1:], np.zeros((series, 1))], axis=1)
        # A delivery is fresh, so it has the whole shelf life ahead of it.
        shelf[:, -1] += arriving
        totals["received"] += arriving

        sold = _sell(shelf, demand[:, day])
        totals["sold"] += sold
        totals["lost"] += demand[:, day] - sold

        # Holding is charged on what is still there at close, before the write-off:
        # stock that expires tonight was held through the day like any other.
        totals["stock_days"] += shelf.sum(axis=1)
        totals["wasted"] += shelf[:, 0]
        shelf = np.concatenate([shelf[:, 1:], np.zeros((series, 1))], axis=1)

        position = shelf.sum(axis=1) + pipeline.sum(axis=1)
        order = _order(targets[:, day], position, plan, mean_daily_demand)
        pipeline[:, -1] += order
        totals["ordered"] += order

    return totals


def _order(target: Floats, position: Floats, plan: Plan, mean_daily_demand: Floats) -> Floats:
    """The Phase 4 supply rules, vectorised over series.

    Mirrors `reorder._apply_rules`: round up to a whole case, respect the supplier
    minimum, then cap, and never cap below one case. A test holds the two together.
    """
    wanted = np.maximum(target - position, 0.0)
    units = np.maximum(wanted, plan.min_order_qty)
    packed = np.ceil(np.round(units / plan.case_pack, 9)) * plan.case_pack
    cap_units = np.maximum(
        np.maximum(mean_daily_demand, 0.0) * plan.max_order_demand_multiple, plan.case_pack
    )
    capped = np.maximum(np.floor(np.round(cap_units / plan.case_pack, 9)), 1.0) * plan.case_pack
    return np.where(wanted > 0, np.minimum(packed, capped), 0.0)


# --------------------------------------------------------------------------------
# Turning forecasts and history into a level to order up to
# --------------------------------------------------------------------------------


def _as_targets(levels: list[Floats], days: int, series: int) -> tuple[Floats, Floats]:
    """Seed decision plus one level per day, with the last day never ordering.

    An order placed at the end of the final simulated day arrives after the window
    closes, so it can neither sell nor spoil. Leaving it out keeps the units ordered
    honest and costs nothing, and it means the decision that would have needed a
    forecast past the horizon is never taken.
    """
    columns = levels[1:] + [np.zeros(series)] * (days - len(levels) + 1)
    return levels[0], np.stack(columns[:days], axis=1)


def usable_days(plan: Plan, horizons: int = MAX_HORIZON) -> int:
    """How many demand days a single forecast origin can support decisions for.

    A decision taken at the end of day `d` reads horizons `d+1` through
    `d + coverage + residual`, and the evaluation week has one origin rather than a
    forecast refreshed each morning. Past the point where that window runs off the
    end of the forecast there is no honest decision left to make. Shortening the
    window instead would quietly change the service level, because the days credited
    as remaining selling time are what set the expiry risk and so the quantile.

    So the simulated week stops where the forecast does: with a two-day coverage
    window and one residual day, seven horizons support five days.
    """
    return max(1, horizons - (plan.coverage_days + plan.residual_days) + 1)


def newsvendor_targets(
    forecasts: pl.DataFrame,
    plan: Plan,
    costs: CostConfig,
    index: list[int],
    days: int,
    service_level: float | None = None,
) -> tuple[Floats, Floats]:
    """Order-up-to levels from the Phase 4 engine, one decision day at a time.

    The week has a single forecast origin rather than one refreshed each morning, so
    the forecast goes stale as the week runs on. That is a limitation of what Phase 3
    wrote to disk, it falls on every policy equally, and ADR 0009 records it. What it
    must not do is change the policy, so every decision reads the same plan and the
    same service level, and the week stops before the window would have to shrink.

    Returns the decision taken at the origin, whose delivery opens the week, and the
    levels for days 0 to `days - 1`.
    """
    allowed = usable_days(plan)
    if days > allowed:
        raise ValueError(
            f"a single origin supports {allowed} days for this plan, not {days}: "
            "shortening the window at the end of the week would change the service level"
        )
    levels = []
    for offset in range(days):
        window = forecasts.filter(pl.col("horizon") > offset).with_columns(
            (pl.col("horizon") - offset).alias("horizon")
        )
        table = orders(window, plan, costs, service_level=service_level)
        levels.append(_align(table.select("series_id", "target_level"), index, "target_level"))
    return _as_targets(levels, days, len(index))


def mean_safety_targets(
    forecasts: pl.DataFrame,
    plan: Plan,
    index: list[int],
    days: int,
    mean_daily_demand: Floats,
    safety_days: float,
) -> tuple[Floats, Floats]:
    """Median forecast over the window, plus a flat safety stock.

    The middle policy: it uses the same forecast as the newsvendor arms but holds a
    fixed cushion rather than reading a quantile, which is what a planner does when
    the forecast has no distribution attached.
    """
    median = quantile_column(POINT_QUANTILE)
    levels = []
    for offset in range(days):
        window = forecasts.filter(
            (pl.col("horizon") > offset) & (pl.col("horizon") <= offset + plan.coverage_days)
        )
        summed = window.group_by("series_id").agg(pl.col(median).sum().alias("level"))
        levels.append(_align(summed, index, "level") + safety_days * mean_daily_demand)
    return _as_targets(levels, days, len(index))


def last_week_targets(
    history: pl.DataFrame,
    dates: list[Date],
    plan: Plan,
    index: list[int],
    multiplier: float,
) -> tuple[Floats, Floats]:
    """What the same weekday sold a week ago, which is what a small store orders on.

    Recorded sales, not recovered demand: this is the policy as it is actually run,
    and a store reading its own till receipts cannot see the demand a stockout hid.
    That blind spot is the baseline's handicap and the reason the comparison matters.
    """
    sales = history.select("series_id", "date", "sale_recorded")
    levels = []
    for offset in range(len(dates)):
        wanted = [
            dates[offset + step] - WEEK
            for step in range(plan.coverage_days)
            if offset + step < len(dates)
        ]
        if not wanted:
            levels.append(np.zeros(len(index)))
            continue
        summed = (
            sales.filter(pl.col("date").is_in(wanted))
            .group_by("series_id")
            .agg(pl.col("sale_recorded").sum().alias("level"))
        )
        levels.append(_align(summed, index, "level") * multiplier)
    return _as_targets(levels, len(dates), len(index))


def _align(frame: pl.DataFrame, index: list[int], column: str) -> Floats:
    joined = (
        pl.DataFrame({"series_id": index})
        .join(frame, on="series_id", how="left")
        .sort("series_id")
        .with_columns(pl.col(column).fill_null(0.0))
    )
    return joined[column].to_numpy().astype(np.float64)


# --------------------------------------------------------------------------------
# Running a policy
# --------------------------------------------------------------------------------


@dataclass
class Stream:
    """One demand stream and everything every policy needs to order against it."""

    index: list[int]
    dates: list[Date]
    demand: Floats
    mean_daily_demand: Floats
    history: pl.DataFrame
    forecasts: dict[str, pl.DataFrame]

    @property
    def days(self) -> int:
        return int(self.demand.shape[1])


def targets_for(
    policy: Policy, stream: Stream, plan: Plan, costs: CostConfig
) -> tuple[Floats, Floats]:
    if policy.name == LAST_WEEK:
        return last_week_targets(
            stream.history, stream.dates, plan, stream.index, policy.multiplier
        )
    if policy.model is None:
        raise ValueError(f"policy {policy.name} needs a forecast model")
    forecasts = stream.forecasts[policy.model]
    if policy.name == MEAN_PLUS_SAFETY:
        return mean_safety_targets(
            forecasts,
            plan,
            stream.index,
            stream.days,
            stream.mean_daily_demand,
            policy.safety_days,
        )
    return newsvendor_targets(
        forecasts, plan, costs, stream.index, stream.days, service_level=policy.service_level
    )


def run_policy(
    policy: Policy,
    stream: Stream,
    plan: Plan,
    supply: SupplyConfig,
    setting: float = float("nan"),
) -> Outcome:
    seed, targets = targets_for(policy, stream, plan, supply.costs)
    return run_with_targets(policy, stream, plan, seed, targets, setting=setting)


def run_with_targets(
    policy: Policy,
    stream: Stream,
    plan: Plan,
    seed: Floats,
    targets: Floats,
    setting: float = float("nan"),
) -> Outcome:
    """Drive the shelf from levels already computed.

    The level to order up to does not depend on the case pack, the minimum or the
    cap — those are applied to the gap between the level and the position. So a
    sweep over pack sizes can reuse one set of levels instead of rebuilding them,
    which is most of the work.
    """
    totals = run_shelf(targets, stream.demand, plan, stream.mean_daily_demand, seed)
    return Outcome(
        policy=policy.name,
        setting=setting,
        days=stream.days,
        series=len(stream.index),
        demand=float(stream.demand.sum()),
        sold=float(totals["sold"].sum()),
        lost=float(totals["lost"].sum()),
        received=float(totals["received"].sum()),
        wasted=float(totals["wasted"].sum()),
        stock_days=float(totals["stock_days"].sum()),
        ordered_days=float(totals["ordered"].sum()),
    )


def sweep(
    policy: Policy,
    stream: Stream,
    plan: Plan,
    supply: SupplyConfig,
    settings: tuple[float, ...] | None = None,
) -> list[Outcome]:
    """The same policy across its own dial, which is what the trade-off curve plots."""
    settings = settings or SWEEPS[policy.name]
    return [
        run_policy(policy.at(setting), stream, plan, supply, setting=setting)
        for setting in settings
    ]
