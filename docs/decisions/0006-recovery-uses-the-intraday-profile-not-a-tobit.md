# 6. Demand recovery uses the intraday profile, not a censored likelihood

**Status:** accepted, 2026-12-10

Two recoverers were built, as planned. A masking test chose between them, and it
chose the simpler one by a wide margin. The censored-likelihood model is kept in the
codebase because the test that rejected it is only meaningful if the rejected method
is real, but it is not the default and should not be made one without new evidence.

## The test

Recovered demand cannot be checked against truth on a stockout day, because the truth
there was never recorded. It can be checked on days that were never censored. For
each sampled series, fully in-stock days were selected, their hours blanked out using
a real `hours_stock_status` array copied from a censored day in the same product
category, and both recoverers fitted on the masked data and scored against the daily
total that was actually sold.

The masks are copied rather than simulated, so the number of hours lost and where
they fall in the day are what the data does rather than what an assumption does. Both
recoverers are fitted **after** masking, so a day under test looks censored to the
fit and contributes nothing to the profile it is scored against.

**Sampling rule.** Series are sampled stratified by demand class on raw sales, up to
1,200 per class, with seed 7: 1,200 smooth, 1,200 erratic, 914 intermittent (all of
them) and 650 lumpy (all of them), 3,964 series in total of 50,000. Up to 6 fully
in-stock days with sales are masked per series, giving **23,531 test days across
3,947 series**. 88.2% of series are smooth, so an unstratified sample would have
measured the smooth case over and over and left the intermittent and lumpy classes to
a handful of series. The stratified sample is also the harder test: the two rarest
classes are the two the methods handle worst.

The sample is a sample for a practical reason as well. The full 50,000 series take
roughly fifteen times as long on the 16 GB laptop this is built on, to move numbers
that are already stable to the third digit across classes of 650 series.

The masked days lose **12.4 of 24 hours** on average.

## The result

Weighted absolute percentage error against known demand, training split:

| Method | All classes | Smooth | Erratic | Intermittent | Lumpy | Bias, all |
|---|---|---|---|---|---|---|
| No recovery | 44.7% | 40.2% | 37.2% | 54.7% | 54.2% | **-44.7%** |
| **Intraday profile** | **26.8%** | **19.8%** | **28.8%** | **27.0%** | **37.8%** | **-2.4%** |
| Censored likelihood | 156.0% | 149.8% | 166.3% | 148.8% | 158.9% | +148.8% |

The profile method beats doing nothing in every class, and nearly removes the bias:
leaving censoring alone understates demand by 44.7%, and the profile method is 2.4%
low. The censored likelihood is worse than doing nothing, by a factor of 3.5.

Accuracy degrades with how much of the day is hidden, as it must. The profile
method's bias stays inside ±2% up to 14 masked hours and its error rises from 2.6% at
one hour lost to 28.5% at twelve. At 24 masked hours nothing is observed to scale
from, the series' own fully stocked level stands in, and the error is 43.6% with a
bias of -10.8%. Per-hour numbers are in
[`reports/tables/recovery_masking_by_hours_train.csv`](../../reports/tables/recovery_masking_by_hours_train.csv).

## Why the censored likelihood loses

Not a tuning failure. The Tobit assumes hourly demand is normal around a
category-and-hour mean. Hourly demand in this dataset is not remotely normal:

- **70.2% of in-stock hours record no sale at all.**
- Mean sales on an in-stock hour are 0.055 normalized units with a standard deviation
  of 0.119, so the spread is 2.2 times the mean.

To put 70% of its mass at or below zero, the fitted normal has to reach a long way
below zero, which forces a large standard deviation. The fitted hourly standard
deviation is 0.20 to 0.22 in day-share units against true hourly shares of 0.002 to
0.094 — between 2.2 and 105 times the share it is meant to disperse. The same large
standard deviation then drives the conditional mean used to fill a censored hour:
E[demand | demand > what was recorded] comes out at 0.13 to 0.19 of a day in every
hour of the day, so a fully censored day would be assigned 3.8 times its true total.
The inverse Mills ratio is doing exactly what the model asks of it; the model is
wrong.

One real implementation error was found and fixed before this comparison, and it is
recorded because it changed the answer: the Tobit was fitted against the series'
long-run demand level but applied against the day's own estimated level. Making the
two consistent moved its error from 204.0% to 156.0%. It still loses.

A censored **count** model — Poisson or negative binomial with a zero floor — is the
right next thing to try, not a better-tuned normal. That is not Phase 2 work: the
profile method already removes almost all of the bias, and a second recoverer that
ties on the masking test would not change a single downstream number.

## The chosen method

For each series, the share of its daily sales falling in each hour is learned from
its fully in-stock days, weighted by volume so a clean day that sold almost nothing
does not count as much as a busy one. A censored day is then scaled up by the profile
mass the stockout removed, and each out-of-stock hour is filled with the larger of
its profile share and whatever it did record — 2.92% of out-of-stock hours still
record a sale, so the shelf emptied part way through and that sale is a floor, not a
measurement.

**All 24 hours of stock status are read, not the 16 the dataset annotates.** 4.81% of
daily sales fall outside 06:00 to 21:00 and an out-of-stock hour there records a sale
about as often as one inside (2.83% against 2.92%), so those hours are censored in
the same way. ADR 0003 has the evidence.

**Shrinkage.** A series' shape is blended with its category's, weighted by how many
fully in-stock days the series has against a prior of 5 days; the category's shape is
blended with the whole split's the same way. This is not decoration: 584 series have
no fully in-stock day in the 90 training days, and the median series has 36. The
demand level a series is scaled to is shrunk the same way, with the category's
clean-day level rescaled by how the series compares to its category on recorded
sales, so a series with no clean day inherits the category's censoring structure
without inheriting a larger store's volume.

**Guards.** Recovered demand is floored at what was recorded, so recovery never
argues a shelf sold less than it did. It is capped at 8 times the recorded total, or
8 times the series' clean-day level on a day that recorded nothing; the cap binds on
0.86% of training days, 95.0% of those on days that lost 16 hours or more. When less
than 5% of the profile survives a stockout, the ratio is too unstable to use and the
series' own clean-day level stands in. All four numbers are in `configs/data.yaml`.

Learned on the training split and applied to both splits. The evaluation week is 7
days and has too few fully in-stock days per series to learn a shape from, and
fitting on it would leak into any later backtest.

## What recovery says about the data

Applied to the training split, with the profile method:

| | Train | Eval |
|---|---|---|
| Days with at least one out-of-stock hour | 60.0% | 56.6% |
| Recorded demand | 4,493,661 | 417,569 |
| Recovered demand | 5,880,342 | 516,399 |
| Hidden demand, all days | **+30.9%** | +23.7% |
| Hidden demand, censored days only | +51.1% | +44.7% |
| Days where the cap binds | 0.86% | 0.82% |

Recovered demand sits above a fully stocked day at every level of stockout, peaking
at 3.17 units on days that lost 21 hours against 0.99 on a fully stocked day. That is
the project's headline finding stated the other way round: a shelf empties because
demand was high.

**Demand classes change, and the plan for Phase 3 changes with them.** Reclassifying
on recovered demand moves 10,334 of 50,000 series. Intermittent and lumpy demand
together fall from 1,564 series (3.1%) to 136 (0.3%); the intermittent class alone
goes from 914 series to 5. Most of the apparent intermittency in this dataset was
stockouts, not demand. Croston and TSB are now worth running on 0.3% of the
catalogue, so they are built in Phase 3 for completeness and the effort goes into the
global quantile model. 8,430 series move from smooth to erratic, which is the
expected cost of recovery: the method adds variance along with the demand.

## What this does not fix

- **A day that never had stock cannot be recovered**, only replaced by the series'
  own clean-day level. 170,717 training days lost all 24 hours. The masking test
  measures that case directly: 43.6% error, 10.8% low.
- **The test days are not a random sample of days.** Only clean days can be masked,
  and stockouts strike the busiest days, so the days available to score on are
  quieter than the days recovery is used on. These numbers rank the methods; they do
  not estimate the error recovery makes in production.
- **Masking blanks an hour completely**, while a real out-of-stock hour records a
  sale 2.92% of the time, so the test is slightly harsher than reality.
- **Substitution is still invisible.** A shopper who could not find one product may
  have bought another, and this data cannot see it, so recovered demand overstates
  what the store would truly have sold by an unknown amount.
