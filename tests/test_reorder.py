"""Tests for the reorder engine.

The engine decides money, and every number it produces is traceable, so most of
these pin exact arithmetic rather than a range. Three of them are property tests:
the quantile read, the ordering quantile staying inside the fitted grid, and the
vectorised policy agreeing with the scalar one on arbitrary input. That last one
matters most — the two paths exist so the dashboard can explain one series while the
pipeline runs 50,000, and a drift between them would be invisible in any single
check.
"""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from fresh.config import CostConfig, PerishabilityProfile, SupplyConfig, SupplyDefaults
from fresh.metrics import POINT_QUANTILE, QUANTILES, quantile_column
from fresh.reorder import (
    BINDING_CAP,
    BINDING_MOQ,
    BINDING_PACK,
    UNCONSTRAINED,
    Inventory,
    Plan,
    crossing_share,
    expiry_risk,
    monotone_quantiles,
    ordering_quantile,
    orders,
    plan_for,
    quantile_from_grid,
    quantile_value,
    recommend,
)

ORIGIN = date(2024, 6, 25)
GRID = [0.3, 0.9, 1.4, 1.7, 1.9]


@pytest.fixture
def costs() -> CostConfig:
    """The shipped cost ratios. Changing these changes every order, so they are not
    invented here: they are the values in configs/supply.yaml."""
    return CostConfig(understock=1.0, overstock=0.05, waste=0.35)


@pytest.fixture
def supply(costs: CostConfig) -> SupplyConfig:
    return SupplyConfig(
        perishability_profiles={
            "ultra_fresh": PerishabilityProfile(shelf_life_days=1, lead_time_days=1),
            "fresh": PerishabilityProfile(shelf_life_days=3, lead_time_days=1),
        },
        defaults=SupplyDefaults(
            profile="fresh",
            case_pack=1.0,
            min_order_qty=0.0,
            max_order_demand_multiple=5.0,
            review_period_days=1,
        ),
        costs=costs,
    )


def forecast_frame(
    rows: list[list[float]],
    series_id: int = 1,
    origin: date = ORIGIN,
) -> pl.DataFrame:
    """A Phase 3 shaped prediction table for one series."""
    frame = pl.DataFrame(
        {
            "series_id": [series_id] * len(rows),
            "origin": [origin] * len(rows),
            "horizon": list(range(1, len(rows) + 1)),
        }
    )
    for index, quantile in enumerate(QUANTILES):
        frame = frame.with_columns(
            pl.Series(quantile_column(quantile), [row[index] for row in rows])
        )
    return frame


# --------------------------------------------------------------------------------
# Reading a quantile the models were never fitted at
# --------------------------------------------------------------------------------


@pytest.mark.parametrize(("quantile", "expected"), list(zip(QUANTILES, GRID, strict=True)))
def test_grid_points_read_back_exactly(quantile: float, expected: float) -> None:
    assert quantile_from_grid(quantile, GRID) == pytest.approx(expected)


def test_between_grid_points_is_linear() -> None:
    # Halfway between q50 (0.9) and q80 (1.4) is 0.65 of the way, by quantile.
    assert quantile_from_grid(0.65, GRID) == pytest.approx(1.15)


def test_outside_the_grid_clamps_rather_than_extrapolating() -> None:
    assert quantile_from_grid(0.01, GRID) == pytest.approx(GRID[0])
    assert quantile_from_grid(0.999, GRID) == pytest.approx(GRID[-1])


def test_crossed_quantiles_are_repaired_before_reading() -> None:
    # q80 fitted below q50: independent models per quantile allow this.
    crossed = [0.3, 0.9, 0.5, 1.7, 1.9]
    # The repair lifts q80 to q50, so anything read between them is flat at 0.9.
    assert quantile_from_grid(0.8, crossed) == pytest.approx(0.9)
    assert quantile_from_grid(0.65, crossed) == pytest.approx(0.9)


def test_crossing_share_counts_rows_not_columns() -> None:
    frame = forecast_frame([[0.3, 0.9, 0.5, 1.7, 1.9], GRID, GRID, GRID])
    assert crossing_share(frame) == pytest.approx(0.25)


def test_monotone_quantiles_never_lowers_a_value() -> None:
    frame = forecast_frame([[0.3, 0.9, 0.5, 1.7, 1.9]]).with_columns(monotone_quantiles())
    read = frame.row(0, named=True)
    values = [read[quantile_column(q)] for q in QUANTILES]
    assert values == sorted(values)
    assert values[1] == pytest.approx(0.9)
    assert values[2] == pytest.approx(0.9)


@given(
    level=st.floats(min_value=0.0, max_value=1.0),
    values=st.lists(
        st.floats(min_value=0.0, max_value=50.0, allow_nan=False),
        min_size=len(QUANTILES),
        max_size=len(QUANTILES),
    ),
)
def test_vectorised_quantile_read_matches_the_scalar_one(
    level: float, values: list[float]
) -> None:
    frame = forecast_frame([values]).with_columns(monotone_quantiles())
    vectorised = frame.select(quantile_value(level).alias("read")).item()
    assert vectorised == pytest.approx(quantile_from_grid(level, values), abs=1e-9)


# --------------------------------------------------------------------------------
# What a series is planned under
# --------------------------------------------------------------------------------


def test_coverage_window_is_capped_at_the_shelf_life() -> None:
    # Lead time plus review period asks for two days; one-day stock cannot hold it.
    ultra = Plan(shelf_life_days=1, lead_time_days=1)
    assert ultra.protection_days == 2
    assert ultra.coverage_days == 1
    assert ultra.residual_days == 0


def test_a_longer_shelf_life_buys_coverage_and_selling_time() -> None:
    fresh = Plan(shelf_life_days=3, lead_time_days=1)
    assert fresh.coverage_days == 2
    assert fresh.residual_days == 1


def test_the_coverage_window_never_exceeds_the_forecast_horizon() -> None:
    plan = Plan(shelf_life_days=30, lead_time_days=2, review_period_days=14)
    assert plan.coverage_days == 7
    assert plan.residual_days == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shelf_life_days": 0, "lead_time_days": 1},
        {"shelf_life_days": 3, "lead_time_days": -1},
        {"shelf_life_days": 3, "lead_time_days": 1, "review_period_days": 0},
        {"shelf_life_days": 3, "lead_time_days": 1, "case_pack": 0.0},
    ],
)
def test_impossible_plans_are_refused(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        Plan(**kwargs)  # type: ignore[arg-type]


def test_every_series_falls_back_to_the_default_profile(supply: SupplyConfig) -> None:
    # category_profiles is empty on purpose: the dataset's category ids are encoded
    # integers, so there is no way to know which is salad.
    assert plan_for(None, supply).shelf_life_days == 3
    assert plan_for(12345, supply).shelf_life_days == 3


# --------------------------------------------------------------------------------
# The ordering quantile
# --------------------------------------------------------------------------------


def test_no_selling_time_left_means_certain_waste(costs: CostConfig) -> None:
    assert expiry_risk(0.0) == pytest.approx(1.0)
    # Cu / (Cu + Co) with Co = 0.05 + 0.35, the one-day shelf life reading.
    assert ordering_quantile(0.0, costs) == pytest.approx(1.0 / 1.4)


def test_more_selling_time_left_means_a_higher_order(costs: CostConfig) -> None:
    quantiles = [ordering_quantile(demand, costs) for demand in (0.0, 0.5, 1.0, 4.0)]
    assert quantiles == sorted(quantiles)
    assert quantiles[0] == pytest.approx(0.714, abs=0.001)
    assert quantiles[-1] < 1.0


@given(residual=st.floats(min_value=0.0, max_value=500.0, allow_nan=False))
def test_the_ordering_quantile_never_reads_the_badly_calibrated_tail(residual: float) -> None:
    """The costs decide the quantile, so this is a check on the costs as much as the
    formula. Whatever the selling time left, the policy asks for something above the
    median and never the 10th percentile, which Phase 3 found badly calibrated and
    could not fix with a conformal offset."""
    costs = CostConfig(understock=1.0, overstock=0.05, waste=0.35)
    quantile = ordering_quantile(residual, costs)
    assert 0.5 < quantile <= costs.understock / (costs.understock + costs.overstock)


def test_plenty_of_selling_time_asks_for_more_than_the_models_were_fitted_at() -> None:
    """At no waste risk the ratio is 0.952 and the top fitted quantile is 0.95, so the
    read clamps. Worth a test of its own: it is the one place the engine asks the
    forecast for something it does not have, and the answer is the 95th percentile
    rather than an invented tail."""
    costs = CostConfig(understock=1.0, overstock=0.05, waste=0.35)
    assert ordering_quantile(50.0, costs) > QUANTILES[-1]
    plan = Plan(shelf_life_days=6, lead_time_days=1, case_pack=0.01)
    rec = recommend(
        1, ORIGIN, [[1.0, 4.0, 6.0, 7.0, 8.0]] * 7, plan, costs, mean_daily_demand=50.0
    )
    assert rec.target_quantile > QUANTILES[-1]
    # Two days covered. Median demand is 4.0 a day, and each day is read at the
    # clamped top of the grid, 8.0, so each contributes a gap of 4.0. The gaps are
    # combined in quadrature rather than summed.
    median_demand = 2 * 4.0
    spread = (2 * (8.0 - 4.0) ** 2) ** 0.5
    assert rec.target_level == pytest.approx(median_demand + spread)


# --------------------------------------------------------------------------------
# The order itself
# --------------------------------------------------------------------------------


def test_a_full_shelf_is_not_reordered(costs: CostConfig) -> None:
    plan = Plan(shelf_life_days=3, lead_time_days=1)
    rec = recommend(1, ORIGIN, [GRID] * 7, plan, costs, on_hand=50.0)
    assert rec.wanted == 0.0
    assert rec.order_units == 0.0
    assert rec.binding_constraint == UNCONSTRAINED


def test_an_empty_shelf_is_ordered_up_to_the_target(costs: CostConfig) -> None:
    # No case pack and no cap in the way, so the order is the target exactly.
    plan = Plan(shelf_life_days=3, lead_time_days=1, case_pack=0.01)
    rec = recommend(1, ORIGIN, [GRID] * 7, plan, costs, mean_daily_demand=10.0)
    assert rec.position == 0.0
    assert rec.order_units == pytest.approx(rec.target_level, abs=0.01)


def test_stock_on_hand_and_in_transit_reduces_the_order(costs: CostConfig) -> None:
    plan = Plan(shelf_life_days=3, lead_time_days=1, case_pack=0.01)
    empty = recommend(1, ORIGIN, [GRID] * 7, plan, costs, mean_daily_demand=10.0)
    held = recommend(
        1, ORIGIN, [GRID] * 7, plan, costs, on_hand=0.5, pipeline=0.25, mean_daily_demand=10.0
    )
    assert held.position == pytest.approx(0.75)
    assert held.wanted == pytest.approx(empty.wanted - 0.75)


def test_stock_that_expires_before_arrival_does_not_count(costs: CostConfig) -> None:
    plan = Plan(shelf_life_days=3, lead_time_days=1, case_pack=0.01)
    rec = recommend(
        1,
        ORIGIN,
        [GRID] * 7,
        plan,
        costs,
        on_hand=2.0,
        expiring_before_arrival=2.0,
        mean_daily_demand=10.0,
    )
    assert rec.position == 0.0
    assert rec.projected_on_hand_at_arrival == 0.0


def test_a_part_case_is_rounded_up_to_a_whole_one(costs: CostConfig) -> None:
    plan = Plan(shelf_life_days=3, lead_time_days=1, case_pack=1.0)
    rec = recommend(1, ORIGIN, [GRID] * 7, plan, costs, on_hand=2.0, mean_daily_demand=10.0)
    assert 0 < rec.wanted < 1.0
    assert rec.order_units == pytest.approx(1.0)
    assert rec.binding_constraint == BINDING_PACK


def test_a_minimum_order_raises_a_small_one(costs: CostConfig) -> None:
    plan = Plan(shelf_life_days=3, lead_time_days=1, case_pack=1.0, min_order_qty=6.0)
    rec = recommend(1, ORIGIN, [GRID] * 7, plan, costs, on_hand=2.0, mean_daily_demand=10.0)
    assert rec.order_units == pytest.approx(6.0)
    assert rec.binding_constraint == BINDING_MOQ


def test_the_cap_stops_a_wild_forecast_becoming_a_wild_order(costs: CostConfig) -> None:
    plan = Plan(shelf_life_days=3, lead_time_days=1, case_pack=1.0, max_order_demand_multiple=2.0)
    wild = [[5.0, 40.0, 90.0, 110.0, 130.0]] * 7
    rec = recommend(1, ORIGIN, wild, plan, costs, mean_daily_demand=1.0)
    assert rec.wanted > 50.0
    assert rec.order_units == pytest.approx(2.0)
    assert rec.binding_constraint == BINDING_CAP


def test_the_cap_never_falls_below_a_single_case(costs: CostConfig) -> None:
    """A series selling a fraction of a case a day would otherwise be capped at zero
    and never ordered for again, which is a stockout the policy chose."""
    plan = Plan(shelf_life_days=3, lead_time_days=1, case_pack=1.0, max_order_demand_multiple=5.0)
    rec = recommend(1, ORIGIN, [GRID] * 7, plan, costs, mean_daily_demand=0.001)
    assert rec.order_units == pytest.approx(1.0)


def test_a_plan_needing_more_forecast_than_exists_is_refused(costs: CostConfig) -> None:
    plan = Plan(shelf_life_days=7, lead_time_days=2)
    with pytest.raises(ValueError, match="horizons of forecast"):
        recommend(1, ORIGIN, [GRID] * 3, plan, costs)


def test_the_explanation_reconciles_with_the_numbers(costs: CostConfig) -> None:
    plan = Plan(shelf_life_days=3, lead_time_days=1)
    rec = recommend(1, ORIGIN, [GRID] * 7, plan, costs, on_hand=0.4, mean_daily_demand=1.0)
    assert rec.target_level == pytest.approx(rec.position + rec.wanted)
    assert rec.arrives_on == ORIGIN + timedelta(days=plan.lead_time_days)
    sentence = rec.sentence()
    assert f"{rec.order_units:.2f} units" in sentence
    assert rec.arrives_on.isoformat() in sentence


def test_a_one_day_window_reads_the_quantile_directly(costs: CostConfig) -> None:
    """With a single day to cover, combining in quadrature has nothing to combine and
    the target is that day's quantile, read at the critical ratio."""
    plan = Plan(shelf_life_days=1, lead_time_days=1)
    rec = recommend(1, ORIGIN, [GRID] * 7, plan, costs)
    assert rec.covers_days == 1
    assert rec.target_level == pytest.approx(quantile_from_grid(rec.target_quantile, GRID))


# --------------------------------------------------------------------------------
# The vectorised path has to agree with the scalar one
# --------------------------------------------------------------------------------


@settings(max_examples=40, deadline=None)
@given(
    on_hand=st.floats(min_value=0.0, max_value=20.0),
    pipeline=st.floats(min_value=0.0, max_value=20.0),
    expiring=st.floats(min_value=0.0, max_value=20.0),
    mean_daily=st.floats(min_value=0.01, max_value=30.0),
    shelf_life=st.integers(min_value=1, max_value=6),
    case_pack=st.sampled_from([0.01, 0.5, 1.0, 6.0]),
    spread=st.floats(min_value=0.0, max_value=8.0),
    level=st.floats(min_value=0.0, max_value=12.0),
)
def test_the_two_paths_give_the_same_order(
    on_hand: float,
    pipeline: float,
    expiring: float,
    mean_daily: float,
    shelf_life: int,
    case_pack: float,
    spread: float,
    level: float,
) -> None:
    assume(expiring <= on_hand)
    costs = CostConfig(understock=1.0, overstock=0.05, waste=0.35)
    plan = Plan(
        shelf_life_days=shelf_life,
        lead_time_days=1,
        case_pack=case_pack,
        min_order_qty=case_pack,
        max_order_demand_multiple=5.0,
    )
    rows = [
        [level, level + spread * 0.5, level + spread, level + spread * 1.3, level + spread * 1.5]
    ] * 7

    scalar = recommend(
        7,
        ORIGIN,
        rows,
        plan,
        costs,
        on_hand=on_hand,
        expiring_before_arrival=expiring,
        pipeline=pipeline,
        mean_daily_demand=mean_daily,
    )
    state = pl.DataFrame(
        {
            "series_id": [7],
            "on_hand": [on_hand],
            "expiring_before_arrival": [expiring],
            "pipeline": [pipeline],
            "mean_daily_demand": [mean_daily],
        }
    )
    vector = orders(forecast_frame(rows, series_id=7), plan, costs, state).row(0, named=True)

    assert vector["order_units"] == pytest.approx(scalar.order_units, abs=1e-9)
    assert vector["target_level"] == pytest.approx(scalar.target_level, abs=1e-9)
    assert vector["target_quantile"] == pytest.approx(scalar.target_quantile, abs=1e-9)
    assert vector["position"] == pytest.approx(scalar.position, abs=1e-9)
    assert vector["binding_constraint"] == scalar.binding_constraint
    assert vector["expected_units_expiring"] == pytest.approx(
        scalar.expected_units_expiring, abs=1e-9
    )


def test_the_policy_runs_with_no_state_at_all(costs: CostConfig) -> None:
    """The engine has to work before a simulator exists, so a missing state frame
    means an empty shelf rather than an error."""
    plan = Plan(shelf_life_days=3, lead_time_days=1)
    frame = pl.concat([forecast_frame([GRID] * 7, series_id=i) for i in range(4)])
    table = orders(frame, plan, costs)
    assert table.height == 4
    assert (table["on_hand"] == 0.0).all()
    assert (table["order_units"] > 0).all()


def test_a_forecast_too_short_for_the_plan_is_refused(costs: CostConfig) -> None:
    plan = Plan(shelf_life_days=7, lead_time_days=2)
    with pytest.raises(ValueError, match="horizons of forecast"):
        orders(forecast_frame([GRID] * 3), plan, costs)


# --------------------------------------------------------------------------------
# Stock that ages
# --------------------------------------------------------------------------------


def test_stock_sells_oldest_first() -> None:
    stock = Inventory()
    stock.receive(2.0, on=ORIGIN, shelf_life_days=3)
    stock.receive(5.0, on=ORIGIN + timedelta(days=1), shelf_life_days=3)
    sold = stock.sell(3.0, on=ORIGIN + timedelta(days=1))
    assert sold == pytest.approx(3.0)
    # The older batch went first and is gone; the newer one lost the remainder.
    assert len(stock.batches) == 1
    assert stock.batches[0].units == pytest.approx(4.0)


def test_stock_past_its_date_is_written_off() -> None:
    stock = Inventory()
    stock.receive(4.0, on=ORIGIN, shelf_life_days=2)
    assert stock.expire(ORIGIN + timedelta(days=1)) == 0.0
    assert stock.on_hand() == pytest.approx(4.0)
    assert stock.expire(ORIGIN + timedelta(days=2)) == pytest.approx(4.0)
    assert stock.on_hand() == 0.0


def test_expired_stock_cannot_meet_demand() -> None:
    stock = Inventory()
    stock.receive(10.0, on=ORIGIN, shelf_life_days=1)
    assert stock.sell(5.0, on=ORIGIN + timedelta(days=1)) == 0.0
    assert stock.on_hand() == pytest.approx(10.0)


def test_demand_above_the_shelf_is_a_lost_sale() -> None:
    stock = Inventory()
    stock.receive(1.5, on=ORIGIN, shelf_life_days=3)
    sold = stock.sell(4.0, on=ORIGIN)
    assert sold == pytest.approx(1.5)
    assert stock.on_hand() == 0.0


def test_the_position_an_order_lands_into_excludes_what_expires_first() -> None:
    stock = Inventory()
    stock.receive(3.0, on=ORIGIN, shelf_life_days=1)
    stock.receive(2.0, on=ORIGIN, shelf_life_days=5)
    arrival = ORIGIN + timedelta(days=1)
    assert stock.on_hand() == pytest.approx(5.0)
    assert stock.on_hand(arrival) == pytest.approx(2.0)
    assert stock.expiring_before(arrival) == pytest.approx(3.0)


def test_nothing_is_received_from_an_empty_order() -> None:
    stock = Inventory()
    stock.receive(0.0, on=ORIGIN, shelf_life_days=3)
    assert stock.batches == []
    assert stock.oldest_age_days(ORIGIN) == 0


# --------------------------------------------------------------------------------
# The service level and the target move together
# --------------------------------------------------------------------------------


@given(
    base=st.floats(min_value=0.1, max_value=40.0, allow_nan=False),
    width=st.floats(min_value=0.0, max_value=20.0, allow_nan=False),
    days=st.integers(min_value=1, max_value=5),
)
@settings(max_examples=40, deadline=None)
def test_asking_for_a_higher_service_level_never_orders_less(
    base: float, width: float, days: int
) -> None:
    """Asking to be covered more of the time cannot mean ordering less of the product.

    The distance from the median to the ordering quantile is added over the window in
    quadrature, which loses the sign. Before that sign was carried through, asking for
    the 20th percentile added the same distance as asking for the 80th and ordered
    more than the median did.
    """
    # A quantile grid that widens away from the median in both directions.
    # Built here rather than taken from the fixture: hypothesis does not reset a
    # function-scoped fixture between generated examples.
    costs = CostConfig(understock=1.0, overstock=0.05, waste=0.35)
    offsets = [level - POINT_QUANTILE for level in QUANTILES]
    rows = [[base + width * offset for offset in offsets] for _ in range(days + 2)]
    frame = forecast_frame(rows)
    plan = Plan(shelf_life_days=3, lead_time_days=1)

    levels = [0.2, 0.3, 0.5, 0.7, 0.9]
    targets = [
        orders(frame, plan, costs, service_level=level)["target_level"].item() for level in levels
    ]
    assert targets == sorted(targets)
    # The median read is exactly the summed median forecast: no spread either way.
    middle = targets[levels.index(0.5)]
    assert middle == pytest.approx(base * plan.coverage_days)


def test_a_service_level_below_the_median_orders_below_the_median(
    costs: CostConfig,
) -> None:
    """The plain statement of the same thing, on numbers that can be read by eye."""
    # q10 1.0, q50 4.0, and the upper quantiles above that, on each of three days.
    frame = forecast_frame([[1.0, 4.0, 6.0, 7.0, 8.0]] * 3)
    plan = Plan(shelf_life_days=3, lead_time_days=1)
    low = orders(frame, plan, costs, service_level=0.3)["target_level"].item()
    mid = orders(frame, plan, costs, service_level=0.5)["target_level"].item()
    assert mid == pytest.approx(8.0)
    assert low < mid
