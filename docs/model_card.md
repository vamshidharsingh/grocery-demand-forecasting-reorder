# Model card — fresh grocery demand forecast and reorder policy

Covers the two models this project ships together: a global quantile forecaster for
daily demand, and the ordering policy that turns its quantiles into an order. They
are one card because neither is usable without the other — the forecast is not a
deliverable, the order is, and the policy is where most of the money turned out to
be.

Every number here was produced by a run in this repository and is written down in
`reports/tables/`. Nothing is quoted from a paper or a README.

| | |
|---|---|
| Version | Phase 6 of 8 |
| Date | 2026-12-14 |
| Owner | Vamshidhar Singh |
| Repository | https://github.com/vamshidharsingh/grocery-demand-forecasting-reorder |
| Licence | MIT (code). Data is CC BY 4.0, see below |

## What it does

Given a store-product and a day, it predicts the distribution of the next seven
days' demand, and then recommends how many units to order today. "Demand", not
"sales": the training target is demand recovered from stockout censoring, because
44.3% of store-product days in this dataset contain an hour with an empty shelf and
their recorded sales are a floor on demand rather than demand.

**Intended use.** Daily replenishment decision support for fresh, short-shelf-life
grocery lines, where a human buyer reviews exceptions. The order quantity comes with
a sentence explaining it, and the binding constraint is reported.

**Out of scope.** Pricing, promotion planning, assortment, substitution, anything
with money attached, and any product whose shelf life, lead time or case pack is not
one of the four profiles in `configs/supply.yaml`.

## The forecast model

| | |
|---|---|
| Type | LightGBM, one gradient-boosted model per quantile |
| Quantiles fitted | 0.1, 0.5, 0.8, 0.9, 0.95 |
| Scope | One global model across all 50,000 store-products, not one per series |
| Features | 37, all computed strictly before the forecast origin |
| Calibration | Conformal offsets per quantile and horizon, fitted on a held-out week |
| Horizon | 7 days from one origin |

One global model rather than one per series: with 90 days of history a per-series
model has almost nothing to learn from, while a global one borrows the weekly shape
and the promotion response from every other series in the category. ADR 0007 records
the decision and the evidence.

**What it actually uses** (gain importance, median model, evaluation run): mean
demand over the last 28 days 31.1% and over the last 14 days 30.0%, so nearly two
thirds between them; then the day's discount 6.1%, the quietest of the last 7 days
4.7%, the last 7 days' mean 3.0%, the series' mean on this weekday 2.9%, the weekday
2.7%. It is a recent-level-and-trend model with a discount adjustment.

### Accuracy

Rolling-origin backtest, three non-overlapping weeks inside the training split, then
the official evaluation week once. Scored against recovered demand throughout, split
by whether the day being forecast contained a stockout hour, because a censored
day's truth is itself a Phase 2 estimate.

WAPE, in-stock days:

| Model | Backtest (436,111 days) | Evaluation week (151,944 days) |
|---|---|---|
| Same weekday last week | 49.5% | 44.9% |
| Mean of the last 7 days | 39.8% | 36.9% |
| LightGBM trained on recorded sales | **33.3%** | **29.9%** |
| LightGBM trained on recovered demand | 35.8% | 30.7% |

WAPE, days a stockout touched:

| Model | Backtest (613,889 days) | Evaluation week (198,056 days) |
|---|---|---|
| LightGBM trained on recorded sales | 40.8% | 41.7% |
| LightGBM trained on recovered demand | **36.9%** | **37.0%** |

The two columns disagree on purpose and the reason is in ADR 0007: days that run out
of stock are busier days, so scoring only on in-stock days is scoring on a sample
selected for low demand, which flatters a model trained on a censored target. The
honest summary is that recovery trades a little accuracy on quiet days for a lot on
the days a buyer actually gets wrong, and removes most of the downward bias.

### Calibration

Conformal calibration is kept. The 80% interval covers 77.8% of outcomes without it
and 81.7% with it on the backtest. Its limit is the lower tail: the 10% quantile
should sit above 10% of outcomes and sits above 17.3%, calibration moves that to
14.5% and no further.

That measurement is the reason for `TRUSTED_QUANTILE_FLOOR = 0.5` in
`fresh/simulate.py`. **Below the median, a read of this model's distribution is not
calibrated and the project does not treat it as a measurement.**

### Tried and rejected

Kept here rather than deleted, because knowing what did not work is part of knowing
what the model is.

| Tried | Result | Kept? |
|---|---|---|
| Tobit censored-likelihood demand recovery | 156.0% WAPE against the profile method's 26.8% on the masking test | No |
| AutoETS per series | Lost to the global model on its own stratified sample | No |
| Croston/TSB per series | Lost on the intermittent and lumpy series it was built for | No |
| MinT hierarchical reconciliation | Fixed coherence, helped stockout days by 1.0 point, cost in-stock days 1.6 | No |
| Weather features | Observed actuals, not forecasts: using them for a future day is leakage | Off by default |
| Conformal calibration | 80% interval 77.8% to 81.7% coverage | Yes |

## The ordering policy

| | |
|---|---|
| Type | Newsvendor order-up-to level, read from the forecast quantiles |
| Coverage window | Lead time plus review period, capped at shelf life and at the horizon |
| Supply assumptions | `configs/supply.yaml`: shelf life 3 days, lead time 1 day, case pack 1.0 |
| Costs | Relative, not currency: understock 1.0, overstock 0.05 a night, waste 0.35 |
| Service level | Tuned on simulated cost over three rolling-origin folds (Phase 6) |

The policy is scored by running its orders through a day-by-day shelf against
recovered demand and counting the two things that go wrong in a fresh aisle: an
empty shelf and a bin. ADR 0009 has the method; ADR 0010 has the tuning.

### What it is worth

At a matched 97% fill rate, forecast-driven ordering throws away 1.88% of deliveries
where ordering last week's sales throws away 14.70%. At every fill rate both models
can reach, ordering on recovered demand wastes 17% to 21% less than ordering on
recorded sales.

### Tuning

See ADR 0010 and `reports/tables/tuning_summary.csv`. The settings below were fitted
on the three rolling-origin folds and read once on the evaluation week afterwards.

| Layer | Tried | Chosen | Worth |
|---|---|---|---|
| Service level | 60 trials per policy, each policy on its own dial | Average forecast plus safety stock, cushion −0.260 days | **43.8%** |
| Case pack and order cap | 40 trials per policy, pack 0.1 to 2.0, cap 1.5× to 8× | Pack 0.633, cap 6.99× — reported, not adopted | 2.2% |
| Model hyperparameters | 8 trials: leaves, learning rate, trees, leaf size, both subsample rates | `num_leaves` 43, `learning_rate` 0.0233, `min_child_samples` 162, `colsample_bytree` 0.685, `subsample` 0.781 | 1.1% |

Confirmed once on the evaluation week after the settings were fixed: 0.1464 to
0.0840 per unit of demand, a 42.6% reduction, at a 96.97% fill rate and 1.85% waste.

The ordering policy that won reads no forecast quantile at all — it sums the median
over the coverage window and subtracts a quarter of a day's demand. The newsvendor
policies' cheapest settings sit below `TRUSTED_QUANTILE_FLOOR`, in the part of the
distribution Phase 3 could not calibrate, and are not used.

## Data

| | |
|---|---|
| Source | [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K), Dingdong Inc. |
| Licence | CC BY 4.0 |
| Citation | arXiv:2505.16319 |
| Period | 2024-03-28 to 2024-07-02, 97 days, contiguous |
| Size | 50,000 store-product series, 898 stores, 865 products, 18 cities, 4.85M rows |
| Split | train 2024-03-28 to 2024-06-25 (90 days), eval 2024-06-26 to 2024-07-02 (7 days) |

**Sales are globally normalized**, multiplied by an undisclosed coefficient. Every
quantity in this project is in normalized units and every cost is a ratio. There are
no currency figures and there cannot be.

**The dataset carries no inventory** — no price, no cost, no on-hand stock, no lead
time, no shelf life, no case pack. Every supply number is an assumption and lives in
one file for that reason.

## Limitations

- **97 days of history**, so yearly seasonality cannot be modelled or tested.
- **The training target is an estimate.** Recovered demand came out of the Phase 2
  masking test at 26.8% WAPE against known truth on artificially censored days.
  Results are reported as gaps between policies rather than as absolute performance.
- **The evaluation truth is itself censored**: 41.0% of evaluation days contain a
  stockout hour.
- **Below the median the quantiles are not calibrated** (see above), which bounds
  what the ordering policy is allowed to read.
- **One shelf-life and lead-time profile is applied to every product.** The category
  ids are encoded integers with no published names, so there is no honest way to say
  which id is leafy greens. `category_profiles` is empty on purpose.
- **The case pack dominates the quantity.** At the shipped pack of 1.0 normalized
  unit, rounding up settles 94.1% of order quantities by itself.
- **The simulated week is five days from a single forecast origin.** Seven horizons
  support five daily decisions for this plan, and the forecast goes stale across
  them. Every policy pays that equally.
- **Substitution is not modelled.** A shopper who cannot find one product may buy
  another, which this data cannot see, so recovered demand slightly overstates what
  a store would truly have sold.
- **No fairness or demographic analysis applies.** The data has no people in it: the
  units are store-product-days.

## Reproducing it

```bash
make all
```

Downloads 115 MB, rebuilds every table and figure in this card, and runs the gates.
The forecast step is the slow one, about 20 minutes on a 16 GB laptop.
