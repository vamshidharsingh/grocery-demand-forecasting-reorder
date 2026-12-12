# 0009 — What the orders are actually worth

Status: accepted
Date: 2026-12-12
Phase: 5 of 8

Phases 2 to 4 each produced a number that was better by some statistical measure:
demand recovered from censored sales, quantiles calibrated, a quantity chosen by a
newsvendor rule. None of that says a grocer is better off. This phase runs each
ordering policy's decisions through the same shelf against the same demand and
counts the only two things that go wrong in a fresh aisle: an empty shelf and a bin.

Every number below comes from `fresh simulate --split eval`, written to
`reports/tables/simulation_facts_eval.json`. The run covers 50,000 store-products
over 2024-06-26 to 2024-06-30, 379,862 units of demand.

## Decision 1 — the demand being simulated is recovered demand

Scoring against recorded sales would grade every policy against a target that
stockouts already pushed down, and would reward a policy for causing the censoring
it is then graded on: order nothing, sell nothing, and score a perfect fill rate
against the sales of an empty shelf.

The cost is that the target is an estimate. The Phase 2 masking test put recovered
demand at 26.8% error against known truth on artificially censored days. That error
falls on all four policies equally, but it is not nothing, and it is why the results
below are reported as gaps between policies rather than as absolute performance.

## Decision 2 — the week stops where the forecast does, at five days

Phase 3 wrote one forecast origin per split, seven horizons deep. A decision taken
at the end of day `d` reads horizons `d+1` through `d + coverage + residual`, three
horizons for the shipped plan. Past day five that window runs off the end.

The tempting fix is to shorten the window for the last decisions. That is wrong in a
way that is easy to miss: the days credited as remaining selling time are what set
the expiry risk, and the expiry risk is what sets the ordering quantile (ADR 0008).
Shortening the window silently lowers the service level on exactly the days where
the comparison is tightest. `usable_days` computes the limit, and
`newsvendor_targets` refuses a longer week rather than shrinking the window.

The forecast still goes stale across the five days, because there is one origin
rather than one refreshed each morning. That is a limitation of what is on disk, it
falls on every policy equally, and it makes these numbers pessimistic rather than
flattering. An order placed at the end of the final day would arrive after the week
closes and could neither sell nor spoil, so every policy leaves that day unordered.

## Decision 3 — a fixed-width array for the shelf, with the readable version as referee

Phase 4's `Inventory` holds FIFO batches in a list and is the clearest statement of
what a shelf does. Running it 50,000 times a day for every point on every sweep is
too slow. The simulator instead holds one numpy array indexed by days of life
remaining and shifts it each day.

Rather than trust that the fast version agrees with the readable one, a hypothesis
test runs both over randomly generated weeks and compares units sold, lost, received
and wasted. A second property test checks the vectorised supply rules against Phase
4's `_apply_rules`.

## Decision 4 — policies are compared at a matched fill rate, not at a matched setting

Comparing two policies at the same dial setting compares two things at once: the
forecast underneath, and how hard the dial was turned. Holding the fill rate fixed
instead asks the question a forecast is supposed to answer — at the service a
shopper sees, what did it cost to deliver? `matched_fill_rates` reads each policy's
own curve at a common fill rate and extrapolates nothing: a policy whose dial cannot
reach a fill rate gets no number at it.

## Decision 5 — the case pack is swept, as ADR 0008 required

Phase 4 found the shipped pack of 1.0 normalized unit settles 94.1% of order
quantities by itself, which makes any comparison at that pack partly a comparison of
rounding. Doubling the pack to 2.0 costs the forecast policies 0.030 to 0.039 per
unit of demand, against a 0.043 spread between the best and worst of them at the
shipped pack. The pack deserves about as much attention as the policy, and it is an
assumption in `configs/supply.yaml` rather than anything measured.

## A Phase 4 bug this phase found

Sweeping the service level below the median was the first thing ever to ask the
Phase 4 engine for a quantile under 0.5, and it came back with nonsense: asking for
the 20th percentile ordered **more** than asking for the 50th.

The cause was in `orders`. The distance from the median to the ordering quantile is
added across the coverage window in quadrature rather than summed, because the
day-to-day forecast errors do not all go wrong at once. Quadrature squares, and
squaring loses the sign. Below the median every gap is negative, and the square
turned the subtraction into an addition, so the target came out above the median
instead of below it.

The fix carries the sign of the summed gaps through the square root. Phase 4 never
hit this because its cost ratios never produce a quantile below 0.7234, and
re-running `fresh reorder --split eval` after the fix changes no reported Phase 4
number — only the last digit of a few floats, from the reordered arithmetic. Two
tests now cover it, one of them a property test over randomly generated quantile
grids asserting that a higher service level never orders less.

## What the run found

At the service level the configured costs pick:

| Policy | Fill rate | Waste | Mean stock | Relative cost per unit |
|---|---|---|---|---|
| Order last week's sales | 91.18% | 3.24% | 1.38 | 0.1450 |
| Average forecast plus safety stock | 99.35% | 8.00% | 3.01 | 0.1464 |
| Newsvendor on recorded sales | 98.46% | 4.14% | 2.12 | **0.1035** |
| Newsvendor on recovered demand | 99.42% | 7.20% | 2.93 | 0.1382 |

Waste at a matched fill rate, read off each policy's own curve:

| Fill rate | Last week's sales | Mean plus safety | Newsvendor, recorded | Newsvendor, recovered |
|---|---|---|---|---|
| 96.0% | 9.70% | 1.54% | 1.73% | **1.38%** |
| 97.0% | 14.70% | 1.88% | 2.29% | **1.88%** |
| 98.0% | — | 2.76% | 3.31% | **2.75%** |
| 98.5% | — | 3.70% | 4.26% | **3.53%** |
| 99.0% | — | 5.47% | 5.88% | **4.63%** |

Three findings, in the order they matter.

**Forecasting beats the rule of thumb by a wide margin.** At a matched 97% fill rate,
ordering last week's sales throws away 14.70% of deliveries where a forecast throws
away 1.88%. The rule of thumb's curve sits above every forecast curve across the
whole swept range, so the gap does not depend on where either dial is set.

**At a matched fill rate, recovering demand pays.** The recovered-demand model wastes
less than the recorded-sales model at every fill rate both can reach: 1.38% against
1.73% at 96%, and 4.63% against 5.88% at 99%. That is 17% to 21% less waste for the
same service, and it is the cleanest answer this project has to the question it was
built around.

**At the service level the costs pick, the recorded-sales model is cheaper anyway,
and that is a finding about the service level rather than about the forecast.** Every
one of the four policies is cheapest at a setting well below the one the critical
ratio chooses, and none of those minima sits on the edge of its sweep:

| Policy | Cheapest setting | Fill rate | Waste | Relative cost |
|---|---|---|---|---|
| Order last week's sales | 1.2× last week | 93.74% | 5.32% | 0.1433 |
| Average forecast plus safety stock | −0.25 days | 97.03% | 1.88% | 0.0840 |
| Newsvendor on recorded sales | quantile 0.50 | 96.44% | 1.91% | 0.0881 |
| Newsvendor on recovered demand | quantile 0.30 | 96.56% | 1.59% | **0.0842** |

Tuned, the recovered-demand model is the cheapest policy and the recorded-sales
model is 4.6% more expensive. Untuned, the ranking reverses, because the
recorded-sales model under-forecasts by roughly the amount needed to cancel a
service level that is too high.

The newsvendor's critical ratio treats each order as a single period, where surplus
is written off against the expiry risk. In a three-day shelf re-ordered daily, most
surplus is not written off at all: it carries into tomorrow and reduces tomorrow's
order. Paying the full overage cost for it over-orders, and the case pack adds a
cushion on top of that.

So the service level should be fitted to simulated cost rather than read off a
formula. Phase 6 tunes on simulated cost, and this is the first thing it should tune.

One caveat on the tuned row: the recovered model's cheapest setting of 0.30 reads
between the 10th and 50th fitted percentiles, where Phase 3 measured the calibration
as poor and could not fix it with an offset. `TRUSTED_QUANTILE_FLOOR` records that
line. The average-plus-safety policy reaches nearly the same cost at 0.0840 without
reading a quantile at all, which is the result to lean on.

## A consistency check that passed

Ordering to the median forecast over the coverage window can be reached two ways:
the average-plus-safety policy at zero safety stock, and the newsvendor at quantile
0.50. They are different code paths — one sums a column, the other runs the Phase 4
engine with an overridden quantile. They agree to every digit recorded: fill
98.0404%, waste 2.7960%, cost 0.088546, mean stock 1.7374 on both.

## What this does not establish

- Five days, one origin, one week of one dataset, with the shelf starting from the
  order placed at that origin. A longer horizon with refreshed forecasts could move
  the ranking, and the staleness penalty grows with the week.
- The cost ratios are assumptions in `configs/supply.yaml`, not measurements. The
  ranking at a matched fill rate does not depend on them; the cheapest settings do
  entirely.
- Sales in this dataset are multiplied by an undisclosed coefficient, so the costs
  are ratios and there is no honest way to attach money to them.
- Shelf life, lead time and case pack are one assumed profile applied to every
  product. The case pack is swept; shelf life and lead time are not.
