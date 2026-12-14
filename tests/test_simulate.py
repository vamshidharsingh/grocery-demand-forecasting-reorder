"""Tests for the day-by-day shelf.

The simulator is the thing that decides which policy wins, so a quiet bug in it
would not show up as an error — it would show up as a conclusion. Two tests carry
most of the weight: the fast array shelf is run against `reorder.Inventory`, the
readable batch implementation from Phase 4, on random demand; and the vectorised
supply rules are run against the scalar ones they mirror.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fresh.config import (
    CostConfig,
    DataConfig,
    PerishabilityProfile,
    SupplyConfig,
    SupplyDefaults,
)
from fresh.metrics import QUANTILES, quantile_column
from fresh.reorder import Inventory, Plan, _apply_rules, plan_for
from fresh.simulate import (
    LAST_WEEK,
    MEAN_PLUS_SAFETY,
    NEWSVENDOR_RAW,
    NEWSVENDOR_RECOVERED,
    Outcome,
    Policy,
    Stream,
    _order,
    last_week_targets,
    mean_safety_targets,
    newsvendor_targets,
    run_policy,
    run_shelf,
    sweep,
    usable_days,
)
from fresh.simulate_report import build_stream, matched_fill_rates

START = date(2024, 6, 26)
GRID = [0.3, 0.9, 1.4, 1.7, 1.9]


@pytest.fixture
def costs() -> CostConfig:
    return CostConfig(understock=1.0, overstock=0.05, waste=0.35)


@pytest.fixture
def supply(costs: CostConfig) -> SupplyConfig:
    return SupplyConfig(
        perishability_profiles={
            "fresh": PerishabilityProfile(shelf_life_days=3, lead_time_days=1)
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


def stream(series: int = 3, days: int = 5, seed: int = 7) -> Stream:
    """A small demand stream with forecasts for both ablation arms."""
    rng = np.random.default_rng(seed)
    index = list(range(series))
    dates = [START + timedelta(days=offset) for offset in range(days)]
    demand = rng.gamma(shape=2.0, scale=0.6, size=(series, days))

    rows = []
    for series_id in index:
        for horizon in range(1, 8):
            rows.append(
                {
                    "series_id": series_id,
                    "origin": START - timedelta(days=1),
                    "horizon": horizon,
                    **{
                        quantile_column(q): value for q, value in zip(QUANTILES, GRID, strict=True)
                    },
                }
            )
    forecast = pl.DataFrame(rows)

    history_rows = []
    for series_id in index:
        for offset in range(-7, days):
            history_rows.append(
                {
                    "series_id": series_id,
                    "date": START + timedelta(days=offset),
                    "sale_recorded": 1.0 + 0.1 * series_id,
                }
            )
    return Stream(
        index=index,
        dates=dates,
        demand=demand,
        mean_daily_demand=np.full(series, 1.2),
        history=pl.DataFrame(history_rows),
        forecasts={"lgbm_raw_conformal": forecast, "lgbm_recovered_conformal": forecast},
    )


# --------------------------------------------------------------------------------
# The shelf itself
# --------------------------------------------------------------------------------


def reference_shelf(
    targets: np.ndarray,
    demand: np.ndarray,
    plan: Plan,
    mean_daily: float,
    seed_target: float,
) -> dict[str, float]:
    """The same week run through the Phase 4 batch inventory, one series, in Python.

    Deliberately written the slow obvious way. If this and `run_shelf` disagree, the
    array version is wrong until proven otherwise.
    """
    stock = Inventory()
    pipeline: dict[int, float] = {}
    totals = dict.fromkeys(("sold", "lost", "received", "wasted", "stock_days"), 0.0)

    first, _ = _apply_rules(max(seed_target - 0.0, 0.0), plan, mean_daily)
    pipeline[plan.lead_time_days - 1] = first

    for day in range(len(demand)):
        today = START + timedelta(days=day)
        arriving = pipeline.pop(0, 0.0)
        pipeline = {offset - 1: units for offset, units in pipeline.items()}
        stock.receive(arriving, on=today, shelf_life_days=plan.shelf_life_days)
        totals["received"] += arriving

        sold = stock.sell(demand[day], on=today)
        totals["sold"] += sold
        totals["lost"] += demand[day] - sold

        totals["stock_days"] += stock.on_hand()
        totals["wasted"] += stock.expire(today + timedelta(days=1))

        position = stock.on_hand() + sum(pipeline.values())
        order, _ = _apply_rules(max(targets[day] - position, 0.0), plan, mean_daily)
        pipeline[plan.lead_time_days - 1] = pipeline.get(plan.lead_time_days - 1, 0.0) + order

    return totals


@settings(max_examples=25, deadline=None)
@given(
    demand=st.lists(
        st.floats(min_value=0.0, max_value=6.0, allow_nan=False), min_size=7, max_size=7
    ),
    targets=st.lists(
        st.floats(min_value=0.0, max_value=9.0, allow_nan=False), min_size=7, max_size=7
    ),
    shelf_life=st.integers(min_value=1, max_value=4),
    case_pack=st.sampled_from([0.01, 1.0, 2.5]),
)
def test_the_fast_shelf_matches_the_readable_one(
    demand: list[float], targets: list[float], shelf_life: int, case_pack: float
) -> None:
    plan = Plan(shelf_life_days=shelf_life, lead_time_days=1, case_pack=case_pack)
    mean_daily = 1.5
    reference = reference_shelf(
        np.array(targets), np.array(demand), plan, mean_daily, seed_target=targets[0]
    )
    fast = run_shelf(
        np.array([targets]),
        np.array([demand]),
        plan,
        np.array([mean_daily]),
        np.array([targets[0]]),
    )
    for key, expected in reference.items():
        assert float(fast[key][0]) == pytest.approx(expected, abs=1e-9), key


@given(
    target=st.floats(min_value=0.0, max_value=40.0),
    position=st.floats(min_value=0.0, max_value=40.0),
    mean_daily=st.floats(min_value=0.01, max_value=20.0),
    case_pack=st.sampled_from([0.01, 0.5, 1.0, 4.0]),
    min_order=st.sampled_from([0.0, 1.0, 5.0]),
)
def test_the_vectorised_supply_rules_match_the_scalar_ones(
    target: float, position: float, mean_daily: float, case_pack: float, min_order: float
) -> None:
    plan = Plan(
        shelf_life_days=3,
        lead_time_days=1,
        case_pack=case_pack,
        min_order_qty=min_order,
        max_order_demand_multiple=5.0,
    )
    scalar, _ = _apply_rules(max(target - position, 0.0), plan, mean_daily)
    vector = _order(np.array([target]), np.array([position]), plan, np.array([mean_daily]))
    assert float(vector[0]) == pytest.approx(scalar, abs=1e-9)


def test_nothing_is_sold_from_an_empty_shelf() -> None:
    plan = Plan(shelf_life_days=3, lead_time_days=1, case_pack=0.01)
    totals = run_shelf(
        np.zeros((1, 3)), np.array([[2.0, 2.0, 2.0]]), plan, np.array([1.0]), np.zeros(1)
    )
    assert totals["sold"][0] == 0.0
    assert totals["lost"][0] == pytest.approx(6.0)
    assert totals["wasted"][0] == 0.0


def test_stock_that_outlives_its_shelf_life_is_wasted() -> None:
    # One delivery of 5 units into a one-day shelf life, and no demand at all.
    plan = Plan(shelf_life_days=1, lead_time_days=1, case_pack=0.01)
    totals = run_shelf(np.zeros((1, 2)), np.zeros((1, 2)), plan, np.array([1.0]), np.array([5.0]))
    assert totals["received"][0] == pytest.approx(5.0)
    assert totals["wasted"][0] == pytest.approx(5.0)


def test_demand_is_met_from_the_stock_closest_to_expiry() -> None:
    """Two batches alive at once, and only one ordering can be right.

    Batch A arrives on day 0 and is sellable on days 0 to 2. Batch B arrives on day 1
    and is sellable on days 1 to 3. One unit of demand lands on day 2's eve, when
    both are on the shelf. Selling it from A leaves one unit of A to expire, for one
    unit of waste. Selling it from B instead would strand all of A, for two. The
    numbers below are the first of those.
    """
    plan = Plan(shelf_life_days=3, lead_time_days=1, case_pack=0.01)
    totals = run_shelf(
        np.array([[4.0, 0.0, 0.0, 0.0]]),
        np.array([[0.0, 1.0, 0.0, 3.0]]),
        plan,
        np.array([1.0]),
        np.array([2.0]),
    )
    assert totals["received"][0] == pytest.approx(4.0)
    assert totals["sold"][0] == pytest.approx(3.0)
    assert totals["wasted"][0] == pytest.approx(1.0)
    assert totals["lost"][0] == pytest.approx(1.0)


def test_stock_lives_exactly_its_shelf_life_in_days() -> None:
    """A two-day shelf life means the day it lands and the day after, not three."""
    plan = Plan(shelf_life_days=2, lead_time_days=1, case_pack=0.01)
    totals = run_shelf(
        np.array([[0.0, 0.0, 0.0]]),
        np.array([[0.0, 1.0, 1.0]]),
        plan,
        np.array([1.0]),
        np.array([2.0]),
    )
    # Sold on day 1, nothing left alive for day 2.
    assert totals["sold"][0] == pytest.approx(1.0)
    assert totals["wasted"][0] == pytest.approx(1.0)
    assert totals["lost"][0] == pytest.approx(1.0)


def test_holding_is_charged_before_the_write_off() -> None:
    """Stock that expires tonight sat on the shelf all day and is charged for it."""
    plan = Plan(shelf_life_days=1, lead_time_days=1, case_pack=0.01)
    totals = run_shelf(np.zeros((1, 1)), np.zeros((1, 1)), plan, np.array([1.0]), np.array([4.0]))
    assert totals["stock_days"][0] == pytest.approx(4.0)
    assert totals["wasted"][0] == pytest.approx(4.0)


# --------------------------------------------------------------------------------
# The policies
# --------------------------------------------------------------------------------


def test_every_policy_orders_something(supply: SupplyConfig) -> None:
    plan = Plan(shelf_life_days=3, lead_time_days=1)
    data = stream()
    for name, model in (
        (LAST_WEEK, None),
        (MEAN_PLUS_SAFETY, "lgbm_recovered_conformal"),
        (NEWSVENDOR_RAW, "lgbm_raw_conformal"),
        (NEWSVENDOR_RECOVERED, "lgbm_recovered_conformal"),
    ):
        outcome = run_policy(Policy(name, model=model), data, plan, supply)
        assert outcome.received > 0, name
        assert 0.0 <= outcome.fill_rate <= 1.0, name
        assert outcome.demand == pytest.approx(float(data.demand.sum()))


def test_every_policy_faces_the_same_demand(supply: SupplyConfig) -> None:
    """The comparison is only fair if the demand stream does not move between runs."""
    plan = Plan(shelf_life_days=3, lead_time_days=1)
    data = stream()
    demands = {
        name: run_policy(Policy(name, model="lgbm_recovered_conformal"), data, plan, supply).demand
        for name in (MEAN_PLUS_SAFETY, NEWSVENDOR_RAW, NEWSVENDOR_RECOVERED)
    }
    assert len(set(round(value, 9) for value in demands.values())) == 1


def test_a_higher_service_level_orders_more(supply: SupplyConfig) -> None:
    plan = Plan(shelf_life_days=3, lead_time_days=1, case_pack=0.01)
    data = stream()
    low = run_policy(
        Policy(NEWSVENDOR_RECOVERED, model="lgbm_recovered_conformal", service_level=0.5),
        data,
        plan,
        supply,
    )
    high = run_policy(
        Policy(NEWSVENDOR_RECOVERED, model="lgbm_recovered_conformal", service_level=0.95),
        data,
        plan,
        supply,
    )
    assert high.received > low.received
    assert high.fill_rate >= low.fill_rate


def test_more_safety_stock_fills_more_and_wastes_more(supply: SupplyConfig) -> None:
    plan = Plan(shelf_life_days=3, lead_time_days=1, case_pack=0.01)
    data = stream()
    lean = run_policy(
        Policy(MEAN_PLUS_SAFETY, model="lgbm_recovered_conformal", safety_days=0.0),
        data,
        plan,
        supply,
    )
    deep = run_policy(
        Policy(MEAN_PLUS_SAFETY, model="lgbm_recovered_conformal", safety_days=3.0),
        data,
        plan,
        supply,
    )
    assert deep.fill_rate >= lean.fill_rate
    assert deep.wasted >= lean.wasted


def test_the_sweep_walks_one_dial_and_leaves_the_rest(supply: SupplyConfig) -> None:
    plan = Plan(shelf_life_days=3, lead_time_days=1, case_pack=0.01)
    outcomes = sweep(
        Policy(NEWSVENDOR_RECOVERED, model="lgbm_recovered_conformal"),
        stream(),
        plan,
        supply,
        settings=(0.5, 0.8, 0.95),
    )
    assert [o.setting for o in outcomes] == [0.5, 0.8, 0.95]
    assert [o.received for o in outcomes] == sorted(o.received for o in outcomes)


def test_the_baseline_reads_recorded_sales_a_week_back(supply: SupplyConfig) -> None:
    plan = Plan(shelf_life_days=3, lead_time_days=1)
    data = stream()
    seed, targets = last_week_targets(data.history, data.dates, plan, data.index, multiplier=1.0)
    # Two days of coverage, every historical day selling the same amount per series.
    assert targets[0, 0] == pytest.approx(2.0 * 1.0)
    assert targets[1, 0] == pytest.approx(2.0 * 1.1)
    assert seed.shape == (3,)


def test_the_average_policy_adds_its_safety_stock_on_top(supply: SupplyConfig) -> None:
    plan = Plan(shelf_life_days=3, lead_time_days=1)
    data = stream()
    _, lean = mean_safety_targets(
        data.forecasts["lgbm_recovered_conformal"],
        plan,
        data.index,
        data.days,
        data.mean_daily_demand,
        0.0,
    )
    _, padded = mean_safety_targets(
        data.forecasts["lgbm_recovered_conformal"],
        plan,
        data.index,
        data.days,
        data.mean_daily_demand,
        2.0,
    )
    # The final column is the unordered last day, which is zero under either setting.
    assert np.allclose(padded[:, :-1] - lean[:, :-1], 2.0 * 1.2)
    assert np.all(padded[:, -1] == lean[:, -1])


def test_one_origin_supports_only_as_many_days_as_its_window_leaves() -> None:
    """Two days of coverage and one residual day eat three of the seven horizons, so a
    decision can be taken on five of them and no more."""
    assert usable_days(Plan(shelf_life_days=3, lead_time_days=1)) == 5
    # A longer lead time reads further ahead, so fewer days are left to decide on.
    assert usable_days(Plan(shelf_life_days=3, lead_time_days=2)) == 4
    # A one-day shelf life needs no residual day and covers only the day it lands on.
    assert usable_days(Plan(shelf_life_days=1, lead_time_days=1)) == 7


def test_a_week_longer_than_the_forecast_is_refused_rather_than_shortened(
    costs: CostConfig,
) -> None:
    """Shrinking the window at the end would quietly lower the service level, because
    remaining selling time is what sets the expiry risk. Better to stop the week."""
    plan = Plan(shelf_life_days=3, lead_time_days=1)
    data = stream(days=5)
    with pytest.raises(ValueError, match="supports 5 days"):
        newsvendor_targets(data.forecasts["lgbm_recovered_conformal"], plan, costs, data.index, 7)


def test_every_policy_leaves_the_last_day_unordered(costs: CostConfig) -> None:
    """An order placed at the end of the final day arrives after the week closes, so it
    can neither sell nor spoil. Counting it would inflate the units ordered for nothing."""
    plan = Plan(shelf_life_days=3, lead_time_days=1)
    data = stream()
    seed, targets = newsvendor_targets(
        data.forecasts["lgbm_recovered_conformal"], plan, costs, data.index, data.days
    )
    assert seed.shape == (3,)
    assert targets.shape == (3, 5)
    assert np.all(targets[:, -1] == 0.0)
    # Every earlier decision is a real one.
    assert np.all(targets[:, :-1] > 0.0)


# --------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------


def test_an_outcome_prices_the_three_mistakes(costs: CostConfig) -> None:
    outcome = Outcome(
        policy=NEWSVENDOR_RECOVERED,
        setting=0.8,
        days=7,
        series=10,
        demand=100.0,
        sold=90.0,
        lost=10.0,
        received=120.0,
        wasted=20.0,
        stock_days=200.0,
        ordered_days=120.0,
    )
    assert outcome.fill_rate == pytest.approx(0.9)
    assert outcome.lost_rate == pytest.approx(0.1)
    assert outcome.waste_rate == pytest.approx(20.0 / 120.0)
    assert outcome.mean_stock == pytest.approx(200.0 / 70.0)
    assert outcome.cost(costs) == pytest.approx(1.0 * 10 + 0.05 * 200 + 0.35 * 20)
    assert outcome.cost_per_unit_demand(costs) == pytest.approx(outcome.cost(costs) / 100.0)


def test_an_empty_stream_does_not_divide_by_zero(costs: CostConfig) -> None:
    outcome = Outcome(
        policy=LAST_WEEK,
        setting=1.0,
        days=0,
        series=0,
        demand=0.0,
        sold=0.0,
        lost=0.0,
        received=0.0,
        wasted=0.0,
        stock_days=0.0,
        ordered_days=0.0,
    )
    assert outcome.fill_rate == 1.0
    assert outcome.waste_rate == 0.0
    assert outcome.mean_stock == 0.0
    assert outcome.cost_per_unit_demand(costs) == 0.0


# --------------------------------------------------------------------------------
# Comparing policies at the same fill rate
# --------------------------------------------------------------------------------


def _point(policy: str, fill: float, waste: float) -> Outcome:
    """An outcome with only the two rates the matched comparison reads."""
    return Outcome(
        policy=policy,
        setting=fill,
        days=5,
        series=1,
        demand=100.0,
        sold=100.0 * fill,
        lost=100.0 * (1.0 - fill),
        received=100.0,
        wasted=100.0 * waste,
        stock_days=0.0,
        ordered_days=100.0,
    )


def test_waste_is_read_off_each_curve_at_the_same_fill_rate() -> None:
    """The comparison a grocer cares about holds the service fixed and asks the price."""
    curve = [
        _point(NEWSVENDOR_RAW, 0.95, 0.02),
        _point(NEWSVENDOR_RAW, 0.99, 0.06),
        _point(NEWSVENDOR_RECOVERED, 0.95, 0.01),
        _point(NEWSVENDOR_RECOVERED, 0.99, 0.05),
    ]
    table = matched_fill_rates(curve, (0.97,))
    read = {row["policy"]: row["waste_rate"] for row in table.iter_rows(named=True)}
    assert read[NEWSVENDOR_RAW] == pytest.approx(0.04)
    assert read[NEWSVENDOR_RECOVERED] == pytest.approx(0.03)


def test_a_policy_that_cannot_reach_a_fill_rate_gets_no_number_at_it() -> None:
    """Reading past the end of a curve would invent a point the simulation never ran.

    A case pack puts a floor under how little a policy can order, so some policies
    genuinely cannot be driven down to a low fill rate at all.
    """
    curve = [_point(NEWSVENDOR_RAW, 0.97, 0.03), _point(NEWSVENDOR_RAW, 0.99, 0.06)]
    table = matched_fill_rates(curve, (0.95, 0.98, 0.995))
    read = {row["fill_rate"]: row["waste_rate"] for row in table.iter_rows(named=True)}
    assert read[0.95] is None
    assert read[0.995] is None
    assert read[0.98] == pytest.approx(0.045)


# --------------------------------------------------------------------------------
# Addressing a rolling-origin fold
# --------------------------------------------------------------------------------


def _save_fold(config: DataConfig) -> tuple[str, list[date]]:
    """Run one fold on the fixture and write its forecasts where Phase 6 reads them."""
    from fresh import backtest, features

    panel = features.panel(config=config)
    classes = features.demand_classes("train", config)
    fold = backtest.folds(panel, count=1, config=config)[0]
    predictions = backtest.run_fold(panel, classes, fold, config, with_slow_models=False)
    backtest.save_predictions(predictions, fold.name, config)
    scored = [fold.origin + timedelta(days=step) for step in range(1, 8)]
    return fold.name, scored


def test_a_fold_is_simulated_on_its_own_week_not_the_start_of_the_split(
    forecast_config: DataConfig,
) -> None:
    """The bug this guards: a fold's week sits in the middle of the training split.

    Taking the simulated days from the head of the recovered split would have driven
    the shelf through the first days of training against a forecast made for a week
    in June, and nothing in the output would have looked wrong.
    """
    name, scored = _save_fold(forecast_config)
    plan = plan_for(None)
    built = build_stream(name, ("lgbm_recovered_conformal",), forecast_config, plan)

    assert built.dates == scored[: usable_days(plan)]
    assert built.demand.shape == (len(built.index), usable_days(plan))
    assert built.demand.sum() > 0.0


def test_a_fold_never_averages_in_the_week_it_is_about_to_be_scored_on(
    forecast_config: DataConfig,
) -> None:
    """The order cap and the safety-stock policy read the mean, so it must not peek."""
    name, _ = _save_fold(forecast_config)
    built = build_stream(name, ("lgbm_recovered_conformal",), forecast_config)

    from fresh.recover_report import scan_recovered

    before = (
        scan_recovered("train", forecast_config)
        .filter(pl.col("date") < min(built.dates))
        .group_by("series_id")
        .agg(pl.col("demand_recovered").mean().alias("mean"))
        .collect()
        .sort("series_id")
    )
    expected = {int(row["series_id"]): row["mean"] for row in before.iter_rows(named=True)}
    for position, series_id in enumerate(built.index):
        assert built.mean_daily_demand[position] == pytest.approx(expected[series_id])


def test_last_weeks_sales_are_counted_once_for_a_fold(forecast_config: DataConfig) -> None:
    """A fold's history and its simulated week come from the same split, so the two
    reads could overlap and double a day's sales."""
    name, _ = _save_fold(forecast_config)
    built = build_stream(name, ("lgbm_recovered_conformal",), forecast_config)
    counted = built.history.group_by("series_id", "date").len()
    assert counted["len"].max() == 1
