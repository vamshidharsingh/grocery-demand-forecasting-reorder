# Fresh Grocery Demand Forecasting and Reorder Engine

Recovers the grocery demand that stockouts hide, forecasts it as a range rather than
a single number, and turns that into daily reorder quantities for perishable goods.

**[Open the live dashboard](https://grocery-demand-forecasting-reorder-butzumsxpgk9wsbxy3ezil.streamlit.app)** — the whole result in about 30 seconds, with
the ordering dial you can turn yourself and watch cost, service and waste move.

![The dashboard's main view: a navy-to-cyan banner carrying the project name and the line "Built by Vamshidhar Singh" with GitHub and LinkedIn links, a headline saying that fitting one ordering setting on three earlier weeks took 42.6% off the cost of running the shelf, and four cards reading 0.0840 cost per unit of demand, 96.97% of demand met, 1.85% of deliveries thrown away, and 50,000 store-products priced on a held-out week.](docs/images/dashboard_overview.png)

*The page a visitor lands on. One ordering setting, fitted on three earlier weeks, took
42.6% off the cost of running the shelf on a week the fitting never saw.*

> **Status: complete, 8 phases of 8** — data contract, verification, exploration,
> demand recovery, probabilistic forecasting, the reorder engine, the stock simulator,
> tuning, the dashboard and the deployment. Every number in this README was produced
> by a run and is reproducible with `make all`.

## The result

**At the same 97% of demand met, forecast-driven ordering throws away 1.9% of
deliveries where ordering last week's sales throws away 14.7%** — an eighth of the
waste for identical service to the shopper.

![Waste against fill rate for four ordering policies, each walked across its own service-level dial. The rule-of-thumb curve sits well above the three forecast curves; among the forecasts, the recovered-demand newsvendor sits lowest.](reports/figures/simulation_waste_against_fill_rate.png)

*Four ordering policies run against the same 50,000 store-products over the same
five days and the same demand, so the only difference between them is the quantity
ordered. Down and to the right is better. Full method in
[ADR 0009](docs/decisions/0009-what-the-orders-are-worth.md).*

Two further results from the same run:

- **Undoing the censoring pays.** At every fill rate both models can reach, ordering
  on recovered demand wastes 17% to 21% less than ordering on recorded sales — 1.38%
  against 1.73% at a 96% fill rate, 4.63% against 5.88% at 99%.
- **The service level matters more than the model.** Fitting one dial to simulated
  cost on three earlier weeks takes **42.6% off the cost** of the best policy on the
  held-out week. Tuning the LightGBM hyperparameters on top of it is worth about a
  hundredth of that.

## The problem

When a shelf runs empty at 3pm, sales for that day stop growing. The shoppers did
not stop wanting the product. Train a forecasting model on sales and call it demand,
and the model learns to order less, which causes more stockouts, which censors the
data further. The loop feeds itself.

This matters most in fresh food, where the alternative error is just as expensive:
order too much and it is thrown away.

## What the data actually shows

![Mean recorded sales against how many trading hours were out of stock. Sales run above the fully-stocked average when a day loses 1 to 8 hours of stock, peaking 52% above it, then collapse once stock is gone for most of the day.](reports/figures/sales_drop_on_stockout_days.png)

*Days that lose 1 to 8 hours of stock still record **more** than a fully stocked day,
peaking 52% above it. A shelf empties because demand was high, not low. Only when
stock is gone for most of the day does the recorded number collapse, to 95% below a
clean day. Both halves are censoring, and the left half hides demand on exactly the
days worth forecasting well.*

![Share of store-product-days out of stock by hour of day, lowest at 5% at 07:00 and rising through the day to 42% at 22:00.](reports/figures/stockout_rate_by_hour.png)

*Shelves are full in the morning and empty by evening. 19.9% of annotated trading
hours are out of stock, and 44.3% of all store-product-days are touched by a stockout
at some point.*

## Three things the field names get wrong

The dataset documentation and most descriptions of it disagree with the data on three
points. Each was checked on all 4,500,000 training rows, and each would quietly bias
every recovered demand estimate.

| Claim | What the data says |
|---|---|
| `hours_stock_status`: 1 means in stock | **1 means out of stock.** The inverted reading agrees with the count column on 2.2% of rows; this one on 100%. |
| `stock_hour6_22_cnt` covers hours 6 to 22 | It covers hours **6 to 21**, a 16-hour window. Reading it as 17 hours agrees on 61.7% of rows. |
| "About 20% of the data has stockouts" | 19.9% of trading **hours**, but **44.3% of days** are touched by one. |

Both corrections are asserted in the test suite and re-checked on every validation
run, because nothing downstream would look wrong if they drifted.

## What is built

| Phase | What it does | Status |
|---|---|---|
| 1. Data contract and exploration | Checksummed download, curated parquet, 12-rule contract, exploration figures, demand classification | Done |
| 2. Demand recovery | Intraday-profile and censored-likelihood methods, chosen by a masking test | Done |
| 3. Probabilistic forecasting | Baselines, LightGBM quantile model, conformal intervals, rolling-origin backtest, the recovery ablation | Done |
| 4. Reorder engine | Newsvendor critical ratio, FIFO age batches, lead time, case packs | Done |
| 5. Inventory simulator | Four policies on one demand stream, waste against fill rate | Done |
| 6. Tuning | Optuna on simulated cost over the rolling folds, tracked in MLflow | Done |
| 7. Dashboard | Streamlit app reading the committed result tables, with the service-level dial as a control | Done |
| 8. Deployment | Pinned requirements for Streamlit Community Cloud, with the host's build and the dropped container recorded | Done |

### Data contract

12 rules per split. The 9 fatal rules pass on both splits and stop the pipeline if
they ever do not. The 3 advisory rules record findings rather than failures. Full
output in [`reports/validation/`](reports/validation/).

| Rule | Train | Eval |
|---|---|---|
| Hourly arrays are 24 long, status in {0,1}, sales non-negative | pass | pass |
| `stock_hour6_22_cnt` equals out-of-stock hours in [6, 22) | pass | pass |
| `sum(hours_sale)` equals `sale_amount` within 1e-6 | pass | pass |
| No duplicate store-product-day, no gaps in any series | pass | pass |
| Out-of-stock hours that still record a sale (advisory) | 772,426 of 26.9M | 59,300 of 1.9M |
| Discount of exactly 0.0, read as missing (advisory) | 16,039 | 1,300 |

That last advisory rule is a finding, not a defect: 2.9% of out-of-stock hours still
sold something, because the flag means the shelf was empty for **part** of the hour.
Those hours are censored, not zero, and the recovery step has to treat them that way.

### Demand classification

![Average demand interval against squared coefficient of variation for 50,000 store-product series, with the Syntetos-Boylan cut points drawn. 88.2% fall in the smooth quadrant.](reports/figures/demand_classes.png)

| Class | Series | Share |
|---|---|---|
| Smooth | 44,110 | 88.2% |
| Erratic | 4,326 | 8.7% |
| Intermittent | 914 | 1.8% |
| Lumpy | 650 | 1.3% |

Classified on raw sales. Recomputed on recovered demand below, where most of the
intermittency turns out to be stockouts rather than demand.

## Recovering the hidden demand

Sales are `min(demand, what was on the shelf)`. Two methods were built to undo that,
and a masking test chose between them: fully in-stock days were taken, their hours
blanked out with a real stockout pattern copied from a censored day in the same
category, and each method scored against the total that was actually sold.

![Weighted absolute percentage error by demand class for no recovery, the intraday profile method and the censored likelihood method. The profile method scores 26.8% against 44.7% for no recovery and 156.0% for the censored likelihood.](reports/figures/recovery_method_choice_train.png)

*23,531 masked days across 3,947 series, sampled evenly across demand classes.
Leaving censoring alone understates demand by 44.7%. The intraday profile method cuts
that to 26.8% and nearly removes the bias, at 2.4% low. The censored-likelihood
(Tobit) model is worse than doing nothing, because hourly demand is nothing like
normal: 70.2% of in-stock hours record no sale at all. The simple method won and the
simple method shipped. Full reasoning in [ADR 0006](docs/decisions/0006-recovery-uses-the-intraday-profile-not-a-tobit.md).*

![Recorded sales and recovered demand against hours out of stock. Recovered demand sits above the fully-stocked line at every level, peaking at 3.17 units on days that lost 21 hours.](reports/figures/recovered_demand_uplift_train.png)

*Once the censoring is undone, a day that ran out of stock is a busier day than one
that never did, at every level of stockout. Across the training split, recovery finds
**30.9% more demand** than the sales column records, and **51.1% more on the days a
stockout touched**.*

### It also changes the forecasting plan

![Demand classes on recorded sales against demand classes on recovered demand. 92% of series classed intermittent on raw sales become smooth once censoring is undone.](reports/figures/demand_class_migration_train.png)

*Phase 1 classified 1,564 series (3.1%) as intermittent or lumpy on raw sales. On
recovered demand that falls to 136 series (0.3%), and the intermittent class alone
drops from 914 to 5. Most of the apparent intermittency was stockouts, not demand.
Croston and TSB are built in Phase 3 anyway, as a standing check; the global quantile
model beats both, and the numbers are below.*

### What recovery cannot do

170,717 training days had no stock at any hour. There is nothing to scale up, so
those days fall back to the series' own fully stocked level; the masking test
measures that case directly at 43.6% error. The test days are also quieter than the
days recovery is used on, because only fully in-stock days can be masked. These
numbers rank the methods; they do not estimate production error.

## Forecasting the next seven days

One LightGBM model per quantile, trained across all 50,000 series at once, forecasts
days 1 to 7 from any origin. Scored on three non-overlapping weeks inside the
training split, each fitted and calibrated only on data from before the week it is
graded on.

![Weighted absolute percentage error and bias for six forecasters on days that stayed in stock. The global model trained on recorded sales scores 33.3% against 49.5% for the same-weekday baseline.](reports/figures/forecast_model_comparison_backtest.png)

*One model across all series cuts the error of the weekday rule of thumb by a third,
from 49.5% to 33.3%. Both baselines run high because a week-old reading of a series
is a poor guide to it. 436,111 store-product-days over three rolling weeks.*

Per-series statistical models were given their home ground and lost on it:

| On the series it was designed for | Pinball loss | WAPE |
|---|---|---|
| Global quantile model | **0.1211** | **51.7%** |
| ETS, one model per series | 0.1690 | 75.5% |
| Global quantile model | **0.1189** | **90.2%** |
| TSB, one model per series | 0.1873 | 150.3% |

*Top pair: 398 series with enough history for ETS. Bottom pair: 133 intermittent or
lumpy series, the kind TSB exists for. Ninety days of history per series is not
enough to fit a model to each one; borrowing across 50,000 of them is.*

### Does recovering demand actually make the forecast better?

This is the question the project is built around, so it was run as a controlled
ablation: the same model, the same features, the same settings, changing only
whether it learned from the sales the tills recorded or from the demand recovered
behind the stockouts. Both are graded against the same truth.

![Weighted absolute percentage error for the two models, split by whether the shelf stayed full. On days the shelf ran empty the recovered-demand model scores 36.9% against 40.8%; on days it stayed full it scores 35.8% against 33.3%.](reports/figures/forecast_ablation_backtest.png)

*The answer splits, and the split is the finding. On the 613,889 days a stockout
touched — the days a reorder decision is actually about — recovering demand cuts the
error from 40.8% to 36.9%. On the 436,111 days the shelf stayed full it costs 2.5
points.*

**Why it goes the other way on the quiet days.** Days that run out are busier days:
on the evaluation week, demand averages 1.29 per series-day on days that stayed in
stock and 1.62 on days a stockout touched. The model cannot know in advance which
days will run out, so its forecast is nearly flat across the two. Grading only on
in-stock days therefore grades on a sample selected for low demand, which flatters a
model trained to under-shoot. Neither subset on its own answers the business
question; Phase 5's simulator prices both kinds of error in money.

![Weighted absolute percentage error by demand class on days a stockout touched, for the two models. The recovered-demand model is lower on all four classes.](reports/figures/forecast_ablation_by_class_backtest.png)

*On the days that matter, recovery wins on every class of series: smooth 37% to 33%,
erratic 56% to 52%, intermittent 46% to 40%, lumpy 76% to 72%. Full reasoning, the
evaluation-week figures and the two methods that were measured and dropped are in
[ADR 0007](docs/decisions/0007-one-global-quantile-model-and-what-the-ablation-really-says.md).*

### A range, not a single number

![Nominal against actual coverage for five quantiles, before and after conformal calibration. The 80% interval moves from 77.8% to 81.7% coverage.](reports/figures/forecast_calibration_backtest.png)

*A reorder policy orders to a service level, so the quantiles have to mean what they
say. Conformal calibration brings the 80% interval from 77.8% to 81.7% coverage. It
does not fix the low quantiles: demand that is zero on most days has no meaningful
10th percentile, and an additive offset cannot invent one.*

### Two things that were tried and dropped

Hierarchical reconciliation (MinT) made the series forecasts and the store-category
totals agree — the gap between the two levels fell from 9.3% to 0.002% — but it did
not make either more accurate, costing 1.6 points on in-stock days to gain 1.0 on
stockout days. It is not in the pipeline. `fresh reconcile` re-runs the comparison.
ETS and TSB are scored every run on their own subsets as a standing check, and are
not used to forecast.

## Turning a forecast into an order

A forecast is five numbers a day. An order is one. Choosing it is a newsvendor
problem: a shopper who finds an empty shelf costs more than a unit held overnight,
but on fresh food a unit held too long is thrown away. The quantile to order up to is
`Cu / (Cu + Co)`, and the overage cost carries the chance that a surplus unit never
sells at all.

![The newsvendor ordering quantile against the demand still expected after the days an order covers. It rises from the 71st percentile at no remaining demand to the 95th, with the four shelf-life profiles marked.](reports/figures/reorder_ordering_quantile.png)

*Shelf life is what moves the order. One-day stock has no second chance, so a surplus
unit is a write-off and the policy orders to the **71st percentile**. Week-long stock
can be sold tomorrow, so the only cost left is a night in the chiller and the policy
orders to the **95th**. The default 3-day profile lands at the 85th. Across the
50,000 series the quantile actually asked for ranges from 0.723 to 0.952, median
0.827.*

Every recommendation carries the reasoning, not just the number, because a quantity a
store manager cannot question is a quantity they will ignore.

![A four-step breakdown of one order: forecast demand 1.82 units, raised to 2.56 at the 84th percentile, reduced to 1.65 by stock already held, then rounded up to 2.00 units.](reports/figures/reorder_order_waterfall.png)

*Forecast, service level, what is already in the store, and the rounding — each step
is a field on the recommendation, so the dashboard can show the whole chain.
`fresh reorder --series N` prints the same chain as a sentence for any store-product.
The opening stock here is an illustration at half the forecast: there is no inventory
in the dataset to read, and on an empty shelf the third step would do nothing.*

### The case pack decides more than the forecast does

![Left, the distribution of one day's orders across 50,000 store-products, median 3 units. Right, the share of orders settled by each rule: 94.1% by rounding to a whole case and 5.9% by the order cap.](reports/figures/reorder_binding_constraints.png)

*Running the policy over every series for one day: mean forecast demand over the
window is 2.27 units, the newsvendor quantile raises the target to 3.19, and rounding
up to a whole case takes the order to 3.63. **94.1% of orders are settled by the case
pack and none by the forecast's own number.** A pack of 1.0 normalized unit is about
a day of demand for the median series, so the rounding rule moves more than the
quantile does. That is an assumption from `configs/supply.yaml`, not a finding about
groceries, and Phase 5 has to sweep it rather than take it as given.*

The policy behaves like an order-up-to rule should. Re-run with the same forecast and
a fuller shelf, and the orders fall away: at stock equal to the forecast the mean
order is 1.37 units, at one and a half times it 81.7% of series order nothing, and at
twice it 99.2% do.

### What this phase does not claim

No fill rate, no waste percentage, no cost. The dataset carries no inventory, so
measuring those needs a simulated shelf, which the next section builds. Every supply
parameter is an assumption in one file, and the dashboard exposes the consequential
ones as sliders. Full reasoning in
[ADR 0008](docs/decisions/0008-how-a-forecast-becomes-an-order.md).

## What the orders are worth

Each policy's decisions run through the same shelf: deliveries arrive after the lead
time, demand is met from the stock closest to expiry, anything unsold at the end of
its shelf life is written off, and demand that finds an empty shelf is lost. The
demand being served is recovered demand, because scoring against recorded sales
would reward a policy for causing the censoring it is then graded on.

At the service level the configured costs pick:

| Policy | Fill rate | Waste | Mean stock | Relative cost per unit |
|---|---|---|---|---|
| Order last week's sales | 91.18% | 3.24% | 1.38 | 0.1450 |
| Average forecast plus safety stock | 99.35% | 8.00% | 3.01 | 0.1464 |
| Newsvendor on recorded sales | 98.46% | 4.14% | 2.12 | **0.1035** |
| Newsvendor on recovered demand | 99.42% | 7.20% | 2.93 | 0.1382 |

Costs are ratios, not currency: a lost unit of demand costs 1.0, a unit thrown away
0.35, and a unit held overnight 0.05 a night.

![Relative cost per unit of demand for the four policies, split into demand lost to an empty shelf, stock thrown away at expiry and stock held overnight. The newsvendor on recorded sales is cheapest at 0.104.](reports/figures/simulation_cost_breakdown.png)

That table is one point on each curve, not a verdict on the forecast behind it. Read
at a matched fill rate instead, which holds the service a shopper sees fixed and asks
what it cost to deliver:

| Fill rate | Last week's sales | Mean plus safety | Newsvendor, recorded | Newsvendor, recovered |
|---|---|---|---|---|
| 96.0% | 9.70% | 1.54% | 1.73% | **1.38%** |
| 97.0% | 14.70% | 1.88% | 2.29% | **1.88%** |
| 98.0% | — | 2.76% | 3.31% | **2.75%** |
| 98.5% | — | 3.70% | 4.26% | **3.53%** |
| 99.0% | — | 5.47% | 5.88% | **4.63%** |

A dash means that policy's dial cannot reach that fill rate at all; nothing is
extrapolated.

### Why the two tables disagree

Every policy is cheapest at a setting far below the one the newsvendor formula
picks. The formula treats each order as a single period, where surplus is written off
against the expiry risk. On a three-day shelf re-ordered daily, most surplus is not
written off: it carries into tomorrow and reduces tomorrow's order. Paying the full
overage cost for it orders too much, and the case pack adds a cushion on top.

The recorded-sales model happens to under-forecast by roughly the amount needed to
cancel that, which is why it wins the first table. Tuned, the ranking matches the
second:

| Policy | Cheapest setting | Fill rate | Waste | Relative cost |
|---|---|---|---|---|
| Order last week's sales | 1.2× last week | 93.74% | 5.32% | 0.1433 |
| Average forecast plus safety stock | −0.25 days | 97.03% | 1.88% | 0.0840 |
| Newsvendor on recorded sales | quantile 0.50 | 96.44% | 1.91% | 0.0881 |
| Newsvendor on recovered demand | quantile 0.30 | 96.56% | 1.59% | **0.0842** |

### The case pack, swept rather than assumed

Phase 4 found the shipped pack settles 94.1% of orders by itself, so the comparison
above is partly a comparison of rounding. Sweeping it does not change the ranking.

![Relative cost per unit of demand against case pack for the four policies, on a log x axis. All forecast policies rise steeply as the pack grows; ordering last week's sales falls instead.](reports/figures/simulation_case_pack_sensitivity.png)

### What the simulation does not claim

Five days, one forecast origin, one week of one dataset. The forecast goes stale
across the week because Phase 3 wrote one origin rather than one refreshed each
morning — a penalty every policy pays equally, which makes these numbers pessimistic
rather than flattering. Shelf life and lead time are a single assumed profile applied
to every product. Full reasoning, including a Phase 4 bug this phase uncovered, in
[ADR 0009](docs/decisions/0009-what-the-orders-are-worth.md).

## Tuning: the dial, then the pack, then the model

Phase 5 ended with a prediction: the newsvendor formula over-orders on a shelf that
is re-ordered daily, so the service level should be the first thing tuned and the
model the last. Phase 6 tested that with Optuna against simulated cost, in that
order, and stopped to report at each layer rather than only at the end.

**Everything was tuned on three rolling-origin weeks inside the training split. The
held-out week was read once, afterwards, and nothing was re-tuned on what it said.**
`fresh confirm` reads the settings out of `reports/tables/tuning_facts.json` rather
than taking them as arguments, so an evaluation number cannot be quoted for a
setting that was never written down as a decision first.

![Relative cost per unit of demand against the fill rate each setting delivered, for four ordering policies. Every policy traces a U: cost falls as the service level drops, reaches a minimum around a 96% fill rate, then rises steeply. A cross marks where each policy ships today, high up the right-hand wall of its curve.](reports/figures/tuning_cost_against_service.png)

*Every Optuna trial of the service-level layer. The crosses are where each policy
ships; the rings are where its study settled. All four ship on the steep right-hand
wall of their own cost curve.*

### What each layer was worth

![Horizontal bars of relative cost per unit of demand, one per tuning layer, each adding one tuned setting to the one above it. The first drop, from tuning the service level, is far larger than the two below it.](reports/figures/tuning_what_each_layer_bought.png)

Tuning the two settings that stack takes the cost of the shipped policy from 0.1587
to 0.0873 on the folds, a 45% reduction. The service level is 43.8 points of that
and the case pack and order cap are 2.2.

The model layer is reported separately because it was priced at the case pack that
ships rather than the one the layer above chose, so it is a controlled comparison
against the shipped model rather than a fourth rung on this ladder. Its answer:
**eight trials, 1.1% cheaper, with every parameter moving towards a smaller and more
regularised model rather than a bigger one.** Simulated cost and pinball loss ranked
all eight trials identically.

![Simulated cost for each of eight LightGBM hyperparameter trials, against a dashed line marking the configuration already shipped. Three trials beat it, the best by about one per cent.](reports/figures/tuning_model_trials.png)

### The honest answer was the simple policy

The policy that wins is **the average forecast plus a safety stock** — it sums the
median column over the coverage window and adds a cushion, and the tuned cushion is
*negative*: a quarter of a day's demand below the median. It never reads between two
fitted percentiles, which matters, because the newsvendor policies do.

Phase 3 measured this model's lower tail as badly calibrated, and
`TRUSTED_QUANTILE_FLOOR = 0.5` records the line. The search was allowed below it
anyway, because stopping at 0.5 would have reported 0.5 as the optimum and hidden
the fact that the curve is still falling there. It is:

- The newsvendor on recovered demand has a real minimum at **quantile 0.330, costing
  0.0899**, with cost rising on both sides of it.
- At the floor, quantile 0.501, it costs **0.0950 and is still falling.** Its
  constrained optimum is the constraint, not an optimum.
- The average-plus-safety policy costs **0.0893** — cheaper than that unconstrained
  minimum, without reading an uncalibrated quantile at all.

So the simple policy wins outright and no caveat is needed. That is now the fifth
time in this project that a plainer method has beaten a cleverer one and been kept
for it, after the Tobit recoverer, ETS, TSB and MinT reconciliation.

### Confirmed once on the held-out week

| Policy | Ships at | Tuned | Saving | Fill rate | Waste |
|---|---|---|---|---|---|
| Order last week's sales | 0.1450 | 0.1423 | 1.9% | 93.18% | 4.74% |
| **Average forecast plus safety stock** | 0.1464 | **0.0840** | **42.6%** | 96.97% | 1.85% |
| Newsvendor on recorded sales | 0.1035 | 0.0879 | 15.1% | 96.63% | 2.02% |
| Newsvendor on recovered demand | 0.1382 | 0.0886 | 35.9% | 98.04% | 2.80% |

The tuning held up on every policy. The winning setting was fitted on three weeks in
June and lands on the evaluation week at 0.0840 — the same cost Phase 5's independent
sweep of that week found as its minimum, reached without having seen it.

Full reasoning, the dead ends and the limits in
[ADR 0010](docs/decisions/0010-tuning-the-dial-before-the-model.md). Every trial of
every layer is in `reports/tables/tuning_trials_*.csv` and tracked in MLflow:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## The dashboard

**Live: [grocery-demand-forecasting-reorder-butzumsxpgk9wsbxy3ezil.streamlit.app](https://grocery-demand-forecasting-reorder-butzumsxpgk9wsbxy3ezil.streamlit.app)**

A Streamlit page that opens on the result, written for a reader who is not a data
scientist: the headline saving, four cards, and a dial a visitor can turn to watch
cost, fill rate and waste move together.

What is on the page, in the order it appears:

| Section | What it shows |
|---|---|
| Headline | What fitting one ordering setting on three earlier weeks took off the cost of the held-out week |
| Four cards | Cost of running the shelf, demand met, thrown away, store-products covered, each with what it was before |
| The result in one picture | Waste against the share of demand met, for all four ordering rules at a matched service level |
| What to do with this | The recommended action, plus the two results that look like recommendations and are not |
| Turn the dial yourself | Cost against the ordering setting, with the week's cheapest point marked, for any of the four rules, and the same week split into write-offs, overnight stock and empty shelves |
| Where the saving came from | What each tuning layer was worth: the service level, the case pack and order cap, and the model |
| If you want the detail | Four collapsed sections: the policy table, how it was tested, method details, and what this does not establish |

### A tour of the page

![The result in one picture: a line chart of waste against the share of demand met for four ordering rules. The rule-of-thumb line sits far above the rest, and the recommended rule is drawn as a heavy line along the bottom.](docs/images/waste_at_matched_service.png)

*The hero chart. Held to the same 97% of demand met, ordering last week's sales throws
away 14.7% of what it receives against 1.88% for the recommended rule.*

![The recommended action panel: order to the average forecast minus 0.26 days of cover, with two cards beside it headed "Reported, not adopted: the pack size" and "Measured, not relied on: the cheapest percentile".](docs/images/recommended_action.png)

*What a planner could act on tomorrow, with the two results that look like
recommendations and are deliberately not presented as ones.*

![The service-level dial: a rule picker set to "Average forecast plus safety stock", a slider at -0.250 extra days of cover, three readouts showing 0.0840 cost per unit of demand, 97.03% of demand met and 1.88% thrown away, and a line chart of cost against the setting with a clear trough at -0.250 days.](docs/images/service_level_dial.png)

*The finding made touchable. The dial snaps to the settings the simulator actually
priced, so every cost on screen is a number a run produced.*

![A bar chart of the share of cost each tuning layer removed: the service level 43.8%, the case pack and order cap 2.2%, and the model hyperparameters 1.1%.](docs/images/tuning_layers.png)

*Where the saving came from. The expensive layer to tune is the model, and it is the
one that bought the least.*

Run it locally instead:

```bash
.venv/bin/fresh dashboard
```

The dial is the finding this project exists to show, made touchable. It snaps to the
settings the simulator actually priced rather than sliding between them, because a
cost read off a line drawn between two simulated points is a number no run produced.

The page reads only `reports/tables/`, so it needs neither the dataset nor a fitted
model and starts in about a second. The two things that are easy to quietly drop in
front of a non-technical audience are on it in plain words: the tuned case pack is
reported and not adopted, and the newsvendor rules are cheapest below the quantile
calibration floor, which makes that optimum an extrapolation. A test fails if a
headline number is ever typed into the page instead of read from a run.

Reasoning, and why there is no REST service, in
[ADR 0011](docs/decisions/0011-a-dashboard-instead-of-an-api.md).

## Run it

```bash
make install
```

```bash
make all
```

`make all` goes from a clean checkout to the reports: install, download, prepare,
validate, explore, recover, backtest, train, reorder, simulate, tune, lint, type
check, test. The download is 115 MB and the full pipeline fits in 16 GB of RAM.

Individual steps:

```bash
.venv/bin/fresh data pull --record-checksums
```

```bash
.venv/bin/fresh data prepare
```

```bash
.venv/bin/fresh data validate
```

```bash
.venv/bin/fresh eda --split train
```

```bash
.venv/bin/fresh recover --split all
```

```bash
.venv/bin/fresh backtest --folds 3
```

```bash
.venv/bin/fresh train
```

```bash
.venv/bin/fresh reorder --split eval
```

```bash
.venv/bin/fresh simulate --split eval
```

```bash
.venv/bin/fresh tune
```

```bash
.venv/bin/fresh dashboard
```

`fresh backtest` scores every forecaster on rolling weeks inside the training split
and takes about 20 minutes. `fresh train` fits on the full training split and scores
the held-out week once. Add `--no-slow-models` to skip ETS and TSB, which fit one
model per series. `fresh reorder` turns a forecast set into orders in a few seconds,
and `fresh reorder --series N` explains one store-product's order in a sentence.
`fresh simulate` runs the four policies and their sweeps through the shelf in
about fifteen seconds. `fresh tune` fits the service level and the supply choices in
about three minutes and then refits the model once per trial, which is the slow part;
`fresh tune --layer service-level` runs only the layer the money is in. `fresh
dashboard` serves the dashboard at http://localhost:8501; it reads the committed
tables in `reports/tables/` and needs neither the dataset nor a fitted model, so it
runs on a fresh clone the moment those tables are in place.

### Deploying it

The dashboard is live at
[grocery-demand-forecasting-reorder-butzumsxpgk9wsbxy3ezil.streamlit.app](https://grocery-demand-forecasting-reorder-butzumsxpgk9wsbxy3ezil.streamlit.app),
deployed on Streamlit Community Cloud from this repository's `main` branch, entry
script `streamlit_app.py`, Python 3.12. Community Cloud takes the Python
version from the app's advanced settings rather than from a file, so it has to be set
there by hand.

The deployed app installs `requirements.txt`, which is deliberately shorter than
`pyproject.toml`: seven packages, no training stack, because the page reads the
committed tables and never fits a model. Before a push that touches the dashboard or
its dependencies, check that the short list is still enough by building an environment
from it alone and running the page end to end:

```bash
python3.12 -m venv /tmp/deploycheck && /tmp/deploycheck/bin/pip install -r requirements.txt && /tmp/deploycheck/bin/python -c "import sys; sys.path.insert(0, '.'); from streamlit.testing.v1 import AppTest; at = AppTest.from_file('streamlit_app.py', default_timeout=120); at.run(); print('exceptions:', [str(e.value) for e in at.exception])"
```

Why Community Cloud and not a container, which is what the brief asked for, is in
[ADR 0012](docs/decisions/0012-deployed-on-streamlit-community-cloud-not-in-a-container.md).

## Project structure

```
fresh/
  config.py      Typed config from configs/*.yaml. No magic numbers elsewhere
  data.py        Checksummed download from Hugging Face
  prepare.py     Raw parquet to the curated daily table, one file per city
  schema.py      The data contract: pandera for columns, polars for structure
  classify.py    Syntetos-Boylan demand classes
  recover.py     The two demand recoverers, fit and transform
  masking.py     The masking test that chooses between them
  recover_report.py  Runs recovery end to end and writes its figures
  features.py    One row per series, origin and horizon. Nothing from after the origin
  forecast.py    Baselines, ETS, TSB, the global quantile model, conformal offsets
  metrics.py     WAPE, MASE, bias, pinball loss and coverage, in one place
  backtest.py    Rolling-origin folds, the ablation, and the one evaluation run
  reconcile.py   MinT reconciliation. Measured, not adopted. See ADR 0007
  forecast_report.py Pools the folds and writes the forecasting figures
  reorder.py     The newsvendor policy, the supply rules and FIFO stock batches
  reorder_report.py  Runs the policy over a forecast set and writes its figures
  simulate.py    The day-by-day shelf, the four policies and the cost scoring
  simulate_report.py Runs the policies and sweeps and writes the result figures
  tune.py        The tuning objective, the search spaces and the MLflow record
  tune_report.py Runs the three tuning layers and writes what each one bought
  dashboard.py   The Streamlit page: layout, charts and the service-level dial
  dashboard_data.py  What the page reads and the arithmetic it does. No Streamlit here
  eda.py         Exploration figures and tables
  charts.py      Shared figure style
  cli.py         The `fresh` command line
streamlit_app.py The entry script Streamlit Cloud looks for. Three lines
configs/
  data.yaml      Source, checksums, hour windows, classification cut points
  supply.yaml    Shelf life, lead time, case packs and relative costs. All assumptions
docs/
  data_card.md   Source, licence, verified facts and known gaps
  model_card.md  What the two models are, what they score and what they cannot do
  decisions/     Short records of the real choices and why
  images/        Dashboard screenshots used in this README
reports/
  validation/    The data contract's output
  figures/       Figures used here and in the dashboard
  tables/        Numbers behind the figures, as CSV and JSON
tests/           194 tests on a synthetic fixture, so CI never downloads the dataset
```

## Data

[FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)
by Dingdong Inc, licensed **CC BY 4.0**, paper [arXiv:2505.16319](https://arxiv.org/abs/2505.16319).
50,000 store-product series across 898 stores, 18 cities and 865 perishable products,
28 March to 2 July 2024. Raw files are not committed; `fresh data pull` fetches them
and verifies their SHA256. Full detail in [`docs/data_card.md`](docs/data_card.md).

## Tech stack

Python 3.12, polars, pandera, LightGBM, statsforecast, Optuna, MLflow, Streamlit,
Altair, typer, pydantic. Tooling: uv, ruff, mypy, pytest, GitHub Actions.

## Limitations

- **Sales are globally normalized**, multiplied by an undisclosed coefficient. Every
  quantity is in "normalized units" and every cost is a ratio. There are no currency
  figures in this project and there will not be any.
- **Shelf life, lead time, case packs and costs are assumptions**, not data. They
  live in `configs/supply.yaml` and are exposed as controls rather than hidden.
- **97 days of history**, so yearly seasonality cannot be modelled or tested. Weekly
  pattern, promotions and holidays are what the data supports.
- **Weather columns are observed actuals, not forecasts.** Using them for a future
  day is leakage, so the default model runs without them.
- **The evaluation truth is itself censored**: 41% of eval days contain a stockout
  hour, so their recorded sales are a floor on demand, not demand.
- **Substitution is not modelled.** A shopper who cannot find one product may buy
  another; this data cannot see that, so recovered demand slightly overstates what a
  store would truly have sold.
- **The case pack dominates the order.** At the configured pack of 1.0 normalized
  unit, rounding settles 94.1% of orders, so the newsvendor quantile is the smaller
  influence on the quantity. The simulator sweeps the pack; doubling it costs more
  than the choice between the best and worst forecast policy.
- **The simulated week is five days from one forecast origin.** Seven horizons only
  support five daily decisions for this plan, and the forecast goes stale across
  them. Every policy pays that equally, so the comparison holds and the absolute
  figures are pessimistic.
- **The simulated truth is recovered demand**, which the masking test put at 26.8%
  error. Results are reported as gaps between policies rather than as absolute
  performance for that reason.
- **The tuned service level is one number for all 50,000 series.** A per-category or
  per-demand-class service level is the obvious next thing to try and is not tried
  here; the dataset's category ids are encoded integers, so a per-category setting
  could be fitted but not explained.
- **The three tuning folds disagree with each other by more than the policies do.**
  The spread between the cheapest and dearest fold is 15% to 17% of the pooled cost,
  against a 5% gap between the best and second-best policy. The ranking is reported
  because it holds in all three folds individually, not because the pooled average
  came out ahead.

## Author

**Vamshidhar Singh**

[GitHub @vamshidharsingh](https://github.com/vamshidharsingh) · [LinkedIn](https://www.linkedin.com/in/vamshidhars1/)
