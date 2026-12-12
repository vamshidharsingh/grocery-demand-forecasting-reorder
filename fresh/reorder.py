"""Turning a forecast into an order quantity for something that rots.

The forecast from Phase 3 is a set of quantiles per store-product per day. An order
is one number. Choosing it is a newsvendor problem: order too little and a shopper
finds an empty shelf, order too much and the surplus is held overnight and may be
written off. The quantile to order up to is the critical ratio Cu / (Cu + Co), and
on a perishable the overage cost Co has to carry the chance that a surplus unit
never sells at all.

Three things in here are decisions rather than arithmetic, and each is argued in
ADR 0008:

* **The ordering quantile is read between the fitted quantiles, not rounded to one.**
  The models are fitted at 0.1, 0.5, 0.8, 0.9 and 0.95; the critical ratio lands
  wherever the costs put it.
* **The coverage window is capped at the shelf life.** The textbook order-up-to
  level covers lead time plus review period. Ordering two days of demand into
  one-day stock buys a day of guaranteed waste.
* **Day quantiles are combined in quadrature, not summed.** Summing quantiles over a
  window assumes a day's forecast error repeats itself exactly the next day.

The engine is deliberately a pure function: forecast quantiles and a stock position
go in, a quantity and an explanation come out. It holds no state and advances no
clock, so the Phase 5 simulator can drive it day by day and compare policies without
the engine knowing which policy it is serving.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date as Date
from datetime import timedelta

import numpy as np
import polars as pl

from fresh import logs
from fresh.config import CostConfig, SupplyConfig, supply_config
from fresh.metrics import POINT_QUANTILE, QUANTILES, quantile_column

log = logs.get("reorder")

# The horizons Phase 3 forecasts. A coverage window cannot reach past this.
MAX_HORIZON = 7

# Order rules, in the order they are applied. The name of the last one to change the
# number is reported as the binding constraint, so the UI can say why a quantity is
# not simply the forecast.
UNCONSTRAINED = "none"
BINDING_PACK = "case_pack"
BINDING_MOQ = "min_order_qty"
BINDING_CAP = "max_order_cap"


# --------------------------------------------------------------------------------
# Reading a quantile that was never fitted
# --------------------------------------------------------------------------------


def monotone_quantiles(quantiles: tuple[float, ...] = QUANTILES) -> list[pl.Expr]:
    """Force the quantile columns to be non-decreasing, left to right.

    One LightGBM model is fitted per quantile, independently, so nothing in the fit
    stops the 80th percentile landing below the 50th on a given row. Reading a
    quantile between two crossed columns would interpolate downwards. A running
    maximum is the cheapest repair that cannot move a quantile the wrong way.
    """
    exprs: list[pl.Expr] = []
    running: pl.Expr | None = None
    for quantile in quantiles:
        column = pl.col(quantile_column(quantile))
        running = column if running is None else pl.max_horizontal(running, column)
        exprs.append(running.alias(quantile_column(quantile)))
    return exprs


def crossing_share(frame: pl.DataFrame, quantiles: tuple[float, ...] = QUANTILES) -> float:
    """Share of rows where at least one quantile column sits below its neighbour."""
    if frame.is_empty():
        return 0.0
    crossed = pl.any_horizontal(
        [
            pl.col(quantile_column(high)) < pl.col(quantile_column(low))
            for low, high in zip(quantiles, quantiles[1:], strict=False)
        ]
    )
    return float(frame.select(crossed.mean()).item())


def _segment(level: pl.Expr, low: float, high: float) -> pl.Expr:
    lower, upper = pl.col(quantile_column(low)), pl.col(quantile_column(high))
    weight = (level - low) / (high - low)
    return lower + weight * (upper - lower)


def quantile_value(
    level: pl.Expr | float,
    quantiles: tuple[float, ...] = QUANTILES,
) -> pl.Expr:
    """Piecewise-linear read of an arbitrary quantile from the fitted grid.

    Outside the grid the nearest fitted quantile is returned rather than an
    extrapolation: there is no evidence in the fit about what lies past the 95th
    percentile, and inventing a tail would quietly inflate every order.

    The clamp is not only a guard. With the configured costs the critical ratio runs
    from 0.714 at certain waste to Cu / (Cu + overstock) = 0.952 when a surplus unit
    is sure to sell later, and the models stop at 0.95. So a long shelf life asks for
    a quantile 0.2 points of a percent above the top fitted one and is served the
    95th instead. The effect on a quantity is far smaller than the forecast error at
    that end of the distribution, but it is a clamp that binds in normal running, not
    a safety net, and ADR 0008 records it. Matches `numpy.interp` by construction,
    and a test pins the two together.
    """
    expression = pl.lit(level) if isinstance(level, int | float) else level
    clamped = expression.clip(quantiles[0], quantiles[-1])
    pairs = list(zip(quantiles, quantiles[1:], strict=False))
    # Built from the top segment inwards, so the lowest segment ends up the outermost
    # test and the first matching one wins.
    read: pl.Expr = pl.col(quantile_column(quantiles[-1]))
    for low, high in reversed(pairs):
        read = pl.when(clamped <= high).then(_segment(clamped, low, high)).otherwise(read)
    return read


def quantile_from_grid(
    level: float,
    values: Sequence[float],
    quantiles: tuple[float, ...] = QUANTILES,
) -> float:
    """The scalar form of `quantile_value`, for one row of fitted quantiles."""
    if len(values) != len(quantiles):
        raise ValueError(f"expected {len(quantiles)} quantile values, got {len(values)}")
    monotone = np.maximum.accumulate(np.asarray(values, dtype=np.float64))
    return float(np.interp(level, np.asarray(quantiles, dtype=np.float64), monotone))


# --------------------------------------------------------------------------------
# What a series is planned under
# --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    """The supply parameters one series is ordered under.

    None of these come from the dataset, which carries no inventory, lead time,
    shelf life or case pack. They come from `configs/supply.yaml` and are
    assumptions; the dashboard shows them as sliders for that reason.
    """

    shelf_life_days: int
    lead_time_days: int
    review_period_days: int = 1
    case_pack: float = 1.0
    min_order_qty: float = 0.0
    max_order_demand_multiple: float = 5.0

    def __post_init__(self) -> None:
        if self.shelf_life_days < 1:
            raise ValueError(f"shelf_life_days must be at least 1, got {self.shelf_life_days}")
        if self.lead_time_days < 0:
            raise ValueError(f"lead_time_days must be non-negative, got {self.lead_time_days}")
        if self.review_period_days < 1:
            raise ValueError(
                f"review_period_days must be at least 1, got {self.review_period_days}"
            )
        if self.case_pack <= 0:
            raise ValueError(f"case_pack must be positive, got {self.case_pack}")

    @property
    def protection_days(self) -> int:
        """Lead time plus review period: the days this order has to answer for.

        Everything already ordered has arrived by the end of the lead time, and the
        next order arrives one review period after that, so the inventory position
        has to cover demand until then.
        """
        return self.lead_time_days + self.review_period_days

    @property
    def coverage_days(self) -> int:
        """Protection window, capped at the shelf life and at the forecast horizon."""
        return max(1, min(self.protection_days, self.shelf_life_days, MAX_HORIZON))

    @property
    def residual_days(self) -> int:
        """Days a surplus unit still has to sell after the window it was bought for.

        Stock arriving on day `lead_time` is sellable through
        `lead_time + shelf_life - 1`. Anything past the coverage window is time a
        surplus unit can still be sold in, which is what makes it less than certain
        to be written off. Clipped at the forecast horizon, so a long shelf life is
        credited only for the days there is a forecast for; that understates the
        selling time and so overstates the waste risk, which is the safe direction.
        """
        last_sellable = min(self.lead_time_days + self.shelf_life_days - 1, MAX_HORIZON)
        return max(0, last_sellable - self.coverage_days)


def plan_for(
    first_category_id: int | None = None,
    supply: SupplyConfig | None = None,
) -> Plan:
    """The plan for a series, from its category's perishability profile.

    `category_profiles` is empty in the shipped config and every series falls back to
    the default profile. The dataset's category ids are encoded integers with no
    published names, so there is no honest way to say which id is salad and which is
    tinned beans.
    """
    supply = supply or supply_config()
    profile = supply.profile_for(first_category_id)
    defaults = supply.defaults
    return Plan(
        shelf_life_days=profile.shelf_life_days,
        lead_time_days=profile.lead_time_days,
        review_period_days=defaults.review_period_days,
        case_pack=defaults.case_pack,
        min_order_qty=defaults.min_order_qty,
        max_order_demand_multiple=defaults.max_order_demand_multiple,
    )


# --------------------------------------------------------------------------------
# The ordering quantile
# --------------------------------------------------------------------------------


def expiry_risk(residual_demand: float) -> float:
    """Share of a surplus unit expected to reach expiry rather than sell later.

    A unit left over at the end of the window it was bought for has `residual_days`
    of shelf life to sell in. Treating arrivals in that window as Poisson, the
    chance that nothing turns up to absorb the unit is exp(-expected demand). At
    zero residual demand the risk is 1, which is the right reading for a one-day
    shelf life and is what `CostConfig.critical_ratio` assumes by default.

    This is an assumption, not a measurement. The dataset has no inventory, so there
    is no held stock anywhere in it to calibrate against. It has the two properties
    the newsvendor needs — one at no remaining demand, falling towards zero as
    remaining demand grows — and Phase 5 can price a different curve.
    """
    return math.exp(-max(residual_demand, 0.0))


def ordering_quantile(residual_demand: float, costs: CostConfig) -> float:
    """The quantile of demand to order up to, for a given amount of selling time left."""
    return costs.critical_ratio(expiry_risk(residual_demand))


# --------------------------------------------------------------------------------
# The recommendation
# --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Recommendation:
    """One order, with everything needed to explain it in plain language.

    The Phase 7 dashboard renders this, so every number a reader might ask about is
    a field rather than something recomputed in the UI: what was forecast, what is
    already in stock or in transit, what the policy wanted, and which rule changed
    it.
    """

    series_id: int
    origin: Date
    arrives_on: Date
    covers_days: int
    target_quantile: float
    expiry_risk: float
    median_demand: float
    target_level: float
    on_hand: float
    expiring_before_arrival: float
    expected_sales_before_arrival: float
    projected_on_hand_at_arrival: float
    pipeline: float
    position: float
    wanted: float
    order_units: float
    binding_constraint: str
    expected_units_expiring: float

    @property
    def service_level_pct(self) -> float:
        return 100.0 * self.target_quantile

    def sentence(self) -> str:
        """The explanation a store manager reads, in units and days, no jargon."""
        quantity = f"{self.order_units:.2f} units"
        when = self.arrives_on.isoformat()
        cover = "day" if self.covers_days == 1 else f"{self.covers_days} days"
        parts = [
            f"Order {quantity} for delivery on {when}.",
            f"Demand over the next {cover} is forecast at {self.median_demand:.2f} units,"
            f" and ordering to the {self.service_level_pct:.0f}th percentile"
            f" means planning for {self.target_level:.2f}.",
        ]
        if self.position > 0:
            parts.append(
                f"{self.position:.2f} units are already covered by stock on hand"
                f" and deliveries on the way."
            )
        if self.binding_constraint == BINDING_PACK:
            parts.append(
                f"Rounded up to a whole case of {self.order_units:.2f}"
                f" from the {self.wanted:.2f} the policy asked for."
            )
        elif self.binding_constraint == BINDING_MOQ:
            parts.append("Raised to the supplier's minimum order.")
        elif self.binding_constraint == BINDING_CAP:
            parts.append(
                "Capped: the forecast asked for more than the order limit for this product."
            )
        if self.expected_units_expiring > 0.005:
            parts.append(
                f"About {self.expected_units_expiring:.2f} units are expected to pass"
                f" their sell-by date and be written off."
            )
        return " ".join(parts)


def _apply_rules(wanted: float, plan: Plan, mean_daily_demand: float) -> tuple[float, str]:
    """Case pack, minimum order and the order cap, applied in that order.

    A case pack is a physical constraint: part cases cannot be bought, so a positive
    requirement rounds up. That matters more here than it looks. Sales in this
    dataset are normalized, the median series sells about one unit a day, and the
    configured pack is 1.0, so rounding up is often most of a day's demand. The
    report measures how often it binds rather than leaving it implied.
    """
    if wanted <= 0:
        return 0.0, UNCONSTRAINED

    binding = UNCONSTRAINED
    units = wanted
    if units < plan.min_order_qty:
        units = plan.min_order_qty
        binding = BINDING_MOQ

    packs = math.ceil(round(units / plan.case_pack, 9))
    packed = packs * plan.case_pack
    if binding == UNCONSTRAINED and packed > wanted + 1e-9:
        binding = BINDING_PACK

    # The cap exists so one wild forecast cannot become one wild order. It is never
    # allowed below a single case: a series whose mean demand is a fraction of a
    # pack would otherwise be capped at zero and never ordered for again.
    cap_units = max(plan.max_order_demand_multiple * max(mean_daily_demand, 0.0), plan.case_pack)
    cap_packs = max(1, math.floor(round(cap_units / plan.case_pack, 9)))
    capped = cap_packs * plan.case_pack
    if packed > capped + 1e-9:
        return capped, BINDING_CAP
    return packed, binding


def recommend(
    series_id: int,
    origin: Date,
    quantiles_by_horizon: Sequence[Sequence[float]],
    plan: Plan,
    costs: CostConfig,
    on_hand: float = 0.0,
    expiring_before_arrival: float = 0.0,
    pipeline: float = 0.0,
    mean_daily_demand: float = 1.0,
) -> Recommendation:
    """One order for one series, with its explanation.

    `quantiles_by_horizon` holds the fitted quantiles for horizon 1 upwards, each in
    the order of `metrics.QUANTILES`. Enough horizons are needed to cover the plan's
    window and the residual days it credits for selling time.
    """
    needed = plan.coverage_days + plan.residual_days
    if len(quantiles_by_horizon) < needed:
        raise ValueError(
            f"plan needs {needed} horizons of forecast, got {len(quantiles_by_horizon)}"
        )

    medians = [quantile_from_grid(POINT_QUANTILE, row) for row in quantiles_by_horizon[:needed]]
    window_medians = medians[: plan.coverage_days]
    residual_demand = sum(medians[plan.coverage_days : needed])

    quantile = ordering_quantile(residual_demand, costs)
    risk = expiry_risk(residual_demand)

    median_demand = sum(window_medians)
    # Quadrature, not a sum of quantiles: see the module docstring and ADR 0008. For
    # a one-day window the two are identical, which is the common case here.
    spread = math.sqrt(
        sum(
            (quantile_from_grid(quantile, row) - quantile_from_grid(POINT_QUANTILE, row)) ** 2
            for row in quantiles_by_horizon[: plan.coverage_days]
        )
    )
    target_level = median_demand + spread

    # Stock already committed. The order-up-to formula works on the whole protection
    # window, so demand before the delivery lands is covered by the window itself and
    # must not be subtracted here as well. `projected_on_hand_at_arrival` below is
    # for the explanation only, which is why it is computed separately.
    position = max(on_hand - expiring_before_arrival, 0.0) + pipeline
    expected_sales_before_arrival = sum(medians[: plan.lead_time_days])
    projected_on_hand_at_arrival = max(
        on_hand - expiring_before_arrival - expected_sales_before_arrival, 0.0
    )

    wanted = max(target_level - position, 0.0)
    order_units, binding = _apply_rules(wanted, plan, mean_daily_demand)

    # Whatever is left when the window closes is exposed to expiry at the rate the
    # critical ratio already assumes, so the two cannot disagree.
    surplus = max(position + order_units - median_demand, 0.0)
    return Recommendation(
        series_id=series_id,
        origin=origin,
        arrives_on=origin + timedelta(days=plan.lead_time_days),
        covers_days=plan.coverage_days,
        target_quantile=quantile,
        expiry_risk=risk,
        median_demand=median_demand,
        target_level=target_level,
        on_hand=on_hand,
        expiring_before_arrival=expiring_before_arrival,
        expected_sales_before_arrival=expected_sales_before_arrival,
        projected_on_hand_at_arrival=projected_on_hand_at_arrival,
        pipeline=pipeline,
        position=position,
        wanted=wanted,
        order_units=order_units,
        binding_constraint=binding,
        expected_units_expiring=surplus * risk,
    )


# --------------------------------------------------------------------------------
# The same policy, across every series at once
# --------------------------------------------------------------------------------

STATE_COLUMNS = ("on_hand", "expiring_before_arrival", "pipeline", "mean_daily_demand")


# An empty shelf and a unit of mean demand, so the engine runs with no state at all.
_DEFAULTS: dict[str, float] = {
    "on_hand": 0.0,
    "expiring_before_arrival": 0.0,
    "pipeline": 0.0,
    "mean_daily_demand": 1.0,
}


def _state_defaults(frame: pl.DataFrame) -> pl.DataFrame:
    """Add any state column the caller left out, and fill the gaps a join opened."""
    frame = frame.with_columns(
        [
            pl.lit(value).alias(name)
            for name, value in _DEFAULTS.items()
            if name not in frame.columns
        ]
    )
    return frame.with_columns([pl.col(name).fill_null(value) for name, value in _DEFAULTS.items()])


def orders(
    forecasts: pl.DataFrame,
    plan: Plan,
    costs: CostConfig,
    state: pl.DataFrame | None = None,
    quantiles: tuple[float, ...] = QUANTILES,
    service_level: float | None = None,
) -> pl.DataFrame:
    """Run the policy over a whole forecast table, one order per series and origin.

    `forecasts` is a Phase 3 prediction table: `series_id`, `origin`, `horizon` and
    one column per fitted quantile. `state` carries the stock position per series,
    defaulting to an empty shelf so the engine can be exercised without a simulator.

    `service_level` replaces the quantile the costs would choose. The costs decide it
    in normal running; the Phase 5 simulator overrides it to sweep a policy across
    service levels and draw the waste-against-fill-rate curve, which is a question
    about the policy rather than about these particular cost ratios.

    Returns the same fields as `Recommendation`, one row per series and origin, so
    the scalar and vectorised paths can be compared directly. A test does exactly
    that.
    """
    if service_level is not None and not 0.0 < service_level < 1.0:
        raise ValueError(f"service_level must be in (0, 1), got {service_level}")
    needed = plan.coverage_days + plan.residual_days
    available = int(forecasts.select(pl.col("horizon").max()).item() or 0)
    if available < needed:
        raise ValueError(f"plan needs {needed} horizons of forecast, got {available}")

    keys = ["series_id", "origin"]
    median = quantile_column(POINT_QUANTILE)
    window = forecasts.filter(pl.col("horizon") <= plan.coverage_days).with_columns(
        monotone_quantiles(quantiles)
    )
    # The ordering quantile depends on demand in the residual days, which is itself a
    # per-series number, so the window quantile cannot be read until the residual
    # window has been summed. Two passes, keyed on series and origin.
    residual = (
        forecasts.filter((pl.col("horizon") > plan.coverage_days) & (pl.col("horizon") <= needed))
        .with_columns(monotone_quantiles(quantiles))
        .group_by(keys)
        .agg(pl.col(median).sum().alias("residual_demand"))
    )
    per_series = (
        window.group_by(keys)
        .agg(
            pl.col(median).sum().alias("median_demand"),
            pl.len().alias("window_days"),
        )
        .join(residual, on=keys, how="left")
        .with_columns(pl.col("residual_demand").fill_null(0.0))
        .with_columns(
            (-pl.col("residual_demand").clip(lower_bound=0.0)).exp().alias("expiry_risk")
        )
        .with_columns(
            pl.lit(service_level).alias("target_quantile")
            if service_level is not None
            else (
                costs.understock
                / (costs.understock + costs.overstock + costs.waste * pl.col("expiry_risk"))
            ).alias("target_quantile")
        )
    )

    # The distance from the median to the ordering quantile is added across the window
    # in quadrature rather than summed, because day-to-day forecast errors do not all
    # go wrong at once. Quadrature loses the sign, so it is put back from the sum of
    # the gaps: below the median every gap is negative and the target has to come out
    # below the median too. Without that, asking for the 20th percentile would order
    # more than asking for the 50th.
    spread = (
        window.join(per_series.select(keys + ["target_quantile"]), on=keys, how="inner")
        .with_columns(
            (quantile_value(pl.col("target_quantile"), quantiles) - pl.col(median)).alias("_gap")
        )
        .group_by(keys)
        .agg((pl.col("_gap").sum().sign() * (pl.col("_gap").pow(2).sum()).sqrt()).alias("spread"))
    )

    lead = (
        forecasts.filter(pl.col("horizon") <= max(plan.lead_time_days, 0))
        .with_columns(monotone_quantiles(quantiles))
        .group_by(keys)
        .agg(pl.col(median).sum().alias("expected_sales_before_arrival"))
    )

    table = (
        per_series.join(spread, on=keys, how="left")
        .with_columns(pl.col("spread").fill_null(0.0))
        .join(lead, on=keys, how="left")
        .with_columns(pl.col("expected_sales_before_arrival").fill_null(0.0))
    )
    if state is not None:
        table = table.join(state, on="series_id", how="left")
    table = _state_defaults(table)

    table = table.with_columns(
        (pl.col("median_demand") + pl.col("spread")).alias("target_level"),
        (
            pl.max_horizontal(pl.col("on_hand") - pl.col("expiring_before_arrival"), pl.lit(0.0))
            + pl.col("pipeline")
        ).alias("position"),
        pl.max_horizontal(
            pl.col("on_hand")
            - pl.col("expiring_before_arrival")
            - pl.col("expected_sales_before_arrival"),
            pl.lit(0.0),
        ).alias("projected_on_hand_at_arrival"),
    ).with_columns(
        pl.max_horizontal(pl.col("target_level") - pl.col("position"), pl.lit(0.0)).alias("wanted")
    )

    table = _rules_expr(table, plan)
    return table.with_columns(
        pl.lit(plan.coverage_days, dtype=pl.Int32).alias("covers_days"),
        (pl.col("origin") + pl.duration(days=plan.lead_time_days)).alias("arrives_on"),
        (
            pl.max_horizontal(
                pl.col("position") + pl.col("order_units") - pl.col("median_demand"),
                pl.lit(0.0),
            )
            * pl.col("expiry_risk")
        ).alias("expected_units_expiring"),
    ).select(
        "series_id",
        "origin",
        "arrives_on",
        "covers_days",
        "target_quantile",
        "expiry_risk",
        "median_demand",
        "target_level",
        "on_hand",
        "expiring_before_arrival",
        "expected_sales_before_arrival",
        "projected_on_hand_at_arrival",
        "pipeline",
        "position",
        "wanted",
        "order_units",
        "binding_constraint",
        "expected_units_expiring",
    )


def _rules_expr(table: pl.DataFrame, plan: Plan) -> pl.DataFrame:
    """The case pack, minimum order and cap rules, as expressions.

    Mirrors `_apply_rules` exactly, including the order the rules are applied in and
    which one is reported as binding. The two are pinned together by a test rather
    than by hope.
    """
    pack = plan.case_pack
    raised = pl.max_horizontal(pl.col("wanted"), pl.lit(plan.min_order_qty))
    packs = (raised / pack).round(9).ceil()
    packed = packs * pack
    cap_units = pl.max_horizontal(
        pl.col("mean_daily_demand").clip(lower_bound=0.0) * plan.max_order_demand_multiple,
        pl.lit(pack),
    )
    cap_packs = pl.max_horizontal((cap_units / pack).round(9).floor(), pl.lit(1.0))
    capped = cap_packs * pack

    wants = pl.col("wanted") > 0
    moq_binds = wants & (pl.col("wanted") < plan.min_order_qty)
    pack_binds = wants & ~moq_binds & (packed > pl.col("wanted") + 1e-9)
    cap_binds = wants & (packed > capped + 1e-9)

    return table.with_columns(
        pl.when(~wants)
        .then(pl.lit(0.0))
        .when(cap_binds)
        .then(capped)
        .otherwise(packed)
        .alias("order_units"),
        pl.when(~wants)
        .then(pl.lit(UNCONSTRAINED))
        .when(cap_binds)
        .then(pl.lit(BINDING_CAP))
        .when(moq_binds)
        .then(pl.lit(BINDING_MOQ))
        .when(pack_binds)
        .then(pl.lit(BINDING_PACK))
        .otherwise(pl.lit(UNCONSTRAINED))
        .alias("binding_constraint"),
    )


# --------------------------------------------------------------------------------
# Stock that ages
# --------------------------------------------------------------------------------


@dataclass
class Batch:
    """Units received on one day, with the last day they may still be sold."""

    received_on: Date
    last_sellable: Date
    units: float


@dataclass
class Inventory:
    """Stock held as dated batches, sold oldest first.

    Shelf life only means anything if the stock remembers when it arrived, so this
    is the piece that turns a shelf life into waste. Phase 5 drives it; Phase 4 uses
    it to project the position an order lands into.
    """

    batches: list[Batch] = field(default_factory=list)

    def receive(self, units: float, on: Date, shelf_life_days: int) -> None:
        if units <= 0:
            return
        last = on + timedelta(days=shelf_life_days - 1)
        self.batches.append(Batch(received_on=on, last_sellable=last, units=units))
        self.batches.sort(key=lambda batch: (batch.last_sellable, batch.received_on))

    def expire(self, on: Date) -> float:
        """Write off everything past its date and report the units lost."""
        kept, wasted = [], 0.0
        for batch in self.batches:
            if batch.last_sellable < on:
                wasted += batch.units
            else:
                kept.append(batch)
        self.batches = kept
        return wasted

    def sell(self, demand: float, on: Date) -> float:
        """Meet as much demand as the shelf can, oldest stock first.

        Returns the units sold. The gap between demand and what came back is the
        lost sale, which is the expensive error in fresh and the one the recovered
        demand from Phase 2 exists to make visible.
        """
        if demand <= 0:
            return 0.0
        sold = 0.0
        for batch in self.batches:
            if batch.last_sellable < on or sold >= demand:
                continue
            take = min(batch.units, demand - sold)
            batch.units -= take
            sold += take
        self.batches = [batch for batch in self.batches if batch.units > 1e-12]
        return sold

    def on_hand(self, on: Date | None = None) -> float:
        """Units held, optionally only those still sellable on a given day."""
        if on is None:
            return sum(batch.units for batch in self.batches)
        return sum(batch.units for batch in self.batches if batch.last_sellable >= on)

    def expiring_before(self, on: Date) -> float:
        """Units that will be written off before the given day."""
        return sum(batch.units for batch in self.batches if batch.last_sellable < on)

    def oldest_age_days(self, on: Date) -> int:
        if not self.batches:
            return 0
        return max((on - batch.received_on).days for batch in self.batches)
