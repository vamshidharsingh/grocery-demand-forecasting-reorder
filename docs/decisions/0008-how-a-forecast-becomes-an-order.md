# 0008: How a forecast becomes an order, and what decides the quantity

Date: 2026-12-12
Status: accepted

## Context

Phase 3 produces five quantiles per store-product per day for seven days. An order
is one number. Everything between the two is a choice, and the dataset settles none
of them: FreshRetailNet-50K carries sales, stock status, discount and weather, and
no price, cost, on-hand stock, lead time, shelf life or case pack. Every supply
parameter below is an assumption living in `configs/supply.yaml`, and the costs are
ratios rather than currency because sales are multiplied by an undisclosed
coefficient.

Six things had to be decided. The last one turned out to matter more than the first
five together, which is the main result of this phase.

## Decision 1: the ordering quantile is read between the fitted ones

The newsvendor critical ratio is `Cu / (Cu + Co)`. With the configured costs —
understock 1.0, overstock 0.05, waste 0.35 — it runs from **0.714** when a surplus
unit is certain to be written off to **0.952** when it is certain to sell later. The
models are fitted at 0.1, 0.5, 0.8, 0.9 and 0.95, so the ratio almost never lands on
one of them.

Rounding to the nearest fitted quantile would move the service level by up to four
points and would do it in whichever direction the grid happened to fall. The
quantile is read by piecewise-linear interpolation across the fitted grid instead,
which is the usual way to invert a discrete CDF and matches `numpy.interp` exactly;
a test pins the vectorised and scalar paths to each other and both to numpy.

Two consequences are worth stating rather than leaving implicit.

**The policy never reads the 10th percentile.** The ratio cannot fall below 0.5
while understock exceeds overage, and with these costs its floor is 0.714. Phase 3
found the 10th percentile badly calibrated — it should hold 10% of days and holds
17.3%, and a conformal offset moved that only to 14.5% — so a policy that leaned on
it would be leaning on the one part of the forecast known to be wrong. It does not.

**The top of the grid is a real limit, not a guard.** The ratio's ceiling of 0.952
is above the top fitted quantile of 0.95. On the evaluation week **1.56% of series
asked for a quantile above 0.95 and were served the 95th**. The gap is two tenths of
a percentage point of service level, far inside the forecast error at that end of
the distribution, and no tail is invented to close it. Fitting a sixth quantile at
0.96 would remove the clamp; it is not worth a sixth model.

## Decision 2: the coverage window is capped at the shelf life

A periodic-review order-up-to policy raises the inventory position to cover demand
over the lead time plus the review period, because everything already ordered has
landed by the end of the lead time and the next order lands one review period later.
With the default profile — 3-day shelf life, 1-day lead time, daily review — that is
a two-day window.

On a perishable this is only reachable if the stock survives the window. Ordering
two days of demand into one-day stock buys a day of guaranteed waste, so the window
is `min(lead time + review period, shelf life)`, and also no longer than the
seven-day forecast. The `ultra_fresh` profile is the case that bites: protection
asks for two days, the shelf life allows one, and the engine covers one.

## Decision 3: day quantiles are combined in quadrature, not summed

A two-day window needs the quantile of two days of demand added together, and the
forecast provides a quantile per day. Summing the two days' 84th percentiles gives
the 84th percentile of the sum only if the two days' errors move together exactly.
Treating them as independent and adding the gaps above the median in quadrature is
the other extreme.

Independence is the assumption taken, so the target is
`sum(medians) + sqrt(sum((quantile - median)^2))`. Summing the quantiles would be
more conservative and would order more. Neither is right: forecast errors on
consecutive days from one model on one series are correlated, somewhere between the
two. This is recorded as an assumption because Phase 5 can price both and pick, and
because for a one-day window — the `ultra_fresh` case — the two are identical and
the question does not arise.

## Decision 4: expiry risk falls exponentially with the selling time left

The overage cost has to carry the chance that a surplus unit is written off rather
than sold the next day, which is what makes `Co` depend on shelf life at all. A unit
left over when its window closes has `residual_days` of life left. Treating demand
arrivals in that time as Poisson, the chance nothing turns up to absorb the unit is
`exp(-expected demand in those days)`.

It is an assumption and is labelled as one. It has the two properties the newsvendor
needs — certainty of waste at no remaining demand, falling towards zero as remaining
demand grows — and the first of those matches the one-day shelf life exactly. There
is no held stock anywhere in this dataset to calibrate a better curve against.

What it produces, per perishability profile, for a series selling one unit a day:

| Profile | Shelf life | Lead time | Window covered | Selling days left | Expiry risk | Orders up to |
|---|---|---|---|---|---|---|
| ultra_fresh | 1 day | 1 day | 1 day | 0 | 1.000 | 71st percentile |
| **fresh (in use)** | **3 days** | **1 day** | **2 days** | **1** | **0.368** | **85th percentile** |
| short_life | 7 days | 2 days | 3 days | 4 | 0.018 | 95th percentile |
| ambient | 14 days | 2 days | 3 days | 4 | 0.018 | 95th percentile |

Across the 50,000 series on the evaluation week, where residual demand is each
series' own rather than one unit, the quantile actually asked for runs from 0.723 to
0.952 with a median of **0.827**.

## Decision 5: the supply rules apply in a fixed order, and the binding one is reported

Case pack first — a part case cannot be bought, so a positive requirement rounds up —
then the supplier minimum, then the order cap. The cap is
`max_order_demand_multiple` times the series' **recovered** mean daily demand, not
its recorded sales: the cap is a bound on real demand, and recorded sales understate
that by 30.9% on the training split. The cap is never allowed below a single case,
because a series selling a fraction of a case a day would otherwise be capped at
zero and never ordered for again, which is a stockout the policy chose.

Every recommendation names the last rule to change its number, so the dashboard can
say why a quantity is not simply the forecast.

## Decision 6: the case pack, not the forecast, sets almost every quantity

This is the finding of the phase, and it was not expected.

Running the policy over all 50,000 series for 2024-06-25, from an empty shelf:

| | Value |
|---|---|
| Mean forecast demand over the window | 2.27 units |
| Mean target level after the newsvendor quantile | 3.19 units |
| Mean units actually ordered | 3.63 units |
| Orders settled by rounding to a whole case | **94.1%** |
| Orders settled by the order cap | 5.9% |
| Orders left at the forecast's own number | **0%** |

A case pack of 1.0 normalized unit is roughly one day of demand for the median
series, so rounding up moves nearly every order, and it adds more on average (0.44
units) than it should be allowed to add quietly. The careful part of this phase —
interpolating the critical ratio to three decimal places — is largely washed out by
a rounding rule taken from a config file.

That does not make the quantile work wrong, and it is not an argument for dropping
it: the quantile still sets the target the rounding rounds, and on a larger series
the pack is a small share of the order. It does mean **Phase 5 must sweep the case
pack as a parameter rather than treating 1.0 as given**, and that any claim about
the newsvendor policy beating a simpler one has to be made at a pack size where the
policy is what decides the quantity. The dashboard exposes it as a slider for the
same reason.

## What the engine is, and is not

It is a pure function. Forecast quantiles and a stock position go in; a quantity and
an explanation come out. It holds no state, advances no clock and has no idea which
policy it is serving, so Phase 5 can drive it day by day and compare four policies
on one demand stream without the engine knowing.

There is no fill rate, waste percentage or cost in this phase, and none in its
report. The dataset has no inventory, so a simulation needs a starting position that
has to be invented, and inventing one here would quietly set the numbers Phase 5
exists to measure. The one figure that shows a part-full shelf — the worked example —
says in its caption that the stock is an illustration.

Stock is held as dated FIFO batches rather than a single number, because a shelf
life means nothing to a quantity that does not remember when it arrived. Nothing in
Phase 4 ages that stock; the class is here so Phase 5 does not have to invent it and
so the tests can pin oldest-first selling and write-off at the date.

## Consequences

- `fresh reorder` runs the policy over a forecast set and writes the tables and
  figures. `fresh reorder --series N` explains one store-product in a sentence.
- The forecast set is an argument everywhere, defaulting to
  `lgbm_recovered_conformal`. The recorded-sales arm is on disk beside it, and
  Phase 5 prices both rather than inheriting Phase 3's choice.
- Quantile columns are forced non-decreasing before anything is read from them, as
  one model is fitted per quantile and nothing in the fit stops them crossing. On
  the evaluation forecasts **0% of rows cross**, so the repair is a guard here, but
  it is cheap and it cannot move a quantile the wrong way.
- Orders read the horizons their lead time and shelf life call for. ADR 0007 warned
  that horizon error in this backtest mixes distance with day of the week, so an
  average across horizons would be meaningless.

## Limitations

- Every supply parameter is an assumption. None of them is in the data.
- `category_profiles` is empty, so all 50,000 series are planned as 3-day stock with
  a 1-day lead time. The dataset's category ids are encoded integers with no
  published names, so there is no honest way to say which is salad and which is
  tinned beans.
- The expiry-risk curve is asserted, not fitted, and the independence assumption
  behind the quadrature is known to be wrong in the direction of under-ordering.
- The order cap credits a long shelf life only for the days there is a forecast for,
  seven, which understates selling time for the `ambient` profile and so overstates
  its waste risk. The direction is safe; the size is not measured.
- None of this is evidence the policy is any good. That is Phase 5.
