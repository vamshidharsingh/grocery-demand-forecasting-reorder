# 0007: One global quantile model, and what the recovery ablation really says

Date: 2026-12-11
Status: accepted

## Context

Phase 2 recovered the demand that stockouts hid, and the masking test showed the
recovery is close to the truth it cannot see (26.8% WAPE against 44.7% for doing
nothing). Phase 3 has to forecast seven days ahead for 50,000 store-product series,
with the uncertainty attached, and answer the question the whole project is built
around: **does training on recovered demand produce a better forecast than training
on the sales the tills recorded?**

Three things had to be decided.

1. What forecasts the series: one model over all of them, or a model each.
2. Whether conformal calibration is worth keeping.
3. Whether hierarchical reconciliation (MinT) is worth keeping.

And then the ablation itself had to be run and read honestly, which turned out to be
the hardest part of the phase.

## How it was measured

A rolling-origin backtest of three non-overlapping weeks inside the 90 training
days: origins 2024-06-04, 2024-06-11 and 2024-06-18, scoring 2024-06-05 to
2024-06-25. Each fold fits on the origins before it (three, four and five weekly
origins), calibrates on the two weeks between the fitted data and the origin, and
forecasts all seven horizons from that origin. Nothing a fold fits or calibrates on
reaches the week it is scored on, and the last fold's scored week ends on the last
training day. Both are asserted in tests rather than trusted, because an off-by-one
here is invisible in the metrics.

The seven-day evaluation split, 2024-06-26 to 2024-07-02, was forecast once, at the
end, after every choice below had already been made on the backtest.

Every result is split into **days the shelf stayed full** and **days a stockout
touched**, and both are reported. On a day that stayed full, recovered demand and
recorded sales are the same number — the recoverer leaves clean days alone, and the
test suite pins it — so on that subset the two arms of the ablation are scored
against identical truth and only their training data differs.

## Decision 1: one global model, not a model per series

| On its own best series | Pinball loss | WAPE |
|---|---|---|
| Global quantile model | **0.1211** | **51.7%** |
| ETS per series | 0.1690 | 75.5% |
| Same weekday last week | 0.1869 | 83.1% |

*398 series with enough history for ETS, 4,437 scored days, pooled over the three folds.*

| On intermittent and lumpy series | Pinball loss | WAPE |
|---|---|---|
| Global quantile model | **0.1189** | **90.2%** |
| TSB | 0.1873 | 150.3% |
| Same weekday last week | 0.2146 | 166.2% |

*133 intermittent or lumpy series, 1,694 scored days, pooled over the three folds.*

The per-series methods were given their home ground — ETS on series with enough
history for it, TSB on the sparse ones it was designed for — and lost on both. One
LightGBM model per quantile, trained across all series at once, is kept. It borrows
strength across 50,000 series, which 90 days of history per series cannot provide
one series at a time.

Against the baselines on all series, in-stock days, pooled over three folds:

| Model | WAPE | Bias | MASE | Pinball |
|---|---|---|---|---|
| Same weekday last week | 49.5% | +15.7% | 0.908 | 0.1631 |
| Average of the last 7 days | 39.8% | +14.8% | 0.719 | 0.1333 |
| Global model, recorded sales | 33.3% | −2.9% | 0.588 | 0.1107 |
| Global model, recovered demand | 35.8% | +9.3% | 0.627 | 0.1212 |

## Decision 2: the ablation splits, and the split is the finding

This is the result the project exists to produce, and it does not come out as a
single number in one direction.

| Pooled over three folds | Trained on recorded sales | Trained on recovered demand |
|---|---|---|
| Days the shelf stayed full (436,111) | **33.3%** | 35.8% |
| Days a stockout touched (613,889) | 40.7% | **36.8%** |

The evaluation week, touched once, says the same thing:

| Evaluation week, 2024-06-26 to 07-02 | Recorded sales | Recovered demand |
|---|---|---|
| Days the shelf stayed full (151,944) | **29.9%** | 30.7% |
| Days a stockout touched (198,056) | 41.7% | **37.0%** |

On stockout days the recovered-demand model wins on every demand class: smooth
37% → 33%, erratic 56% → 52%, intermittent 46% → 40%, lumpy 76% → 72%.

### Why the in-stock result goes the other way

The obvious reading — "recovery makes the forecast worse on clean days, so it was a
mistake" — is wrong, and the data says why.

Days that run out of stock are busier days. On the evaluation week, mean recovered
demand is **1.29 per series-day on days that stayed in stock and 1.62 on days a
stockout touched**, 25% higher. The model cannot know in advance which days will run
out, and its forecast is accordingly almost flat across the two: 1.269 against 1.241.

So scoring only on in-stock days is scoring on a sample selected for low demand. A
model trained on recorded sales learned from a target that stockouts pushed
downwards, so it forecasts low, and on a low-demand subsample that looks like
accuracy. The recovered-demand model forecasts the demand a day would have had, which
is right on average and too high on the quiet days it is being graded on.

The Phase 2 masking test already settled the underlying question on ground truth it
could check: recovery cut the error on censored days from 44.7% to 26.8%. Phase 3's
in-stock number does not contradict that; it measures something else.

**What this means for the project.** Neither subset alone answers the business
question. WAPE on a selected subsample is not the objective — the objective is the
cost of ordering too little or too much, and the two errors do not cost the same.
Phase 5's reorder simulator prices them. Phase 3's job is to produce both arms, both
subsets and an honest account of what they measure, and to hand all four forecast
sets forward. It does.

**Which model Phase 5 starts from.** The recovered-demand model, calibrated. It is
better on 58.5% of the days, better on every demand class there, and it is the arm
whose target is the quantity a reorder policy actually needs. The recorded-sales arm
is kept and written to disk beside it so the simulator can price both rather than
inherit this choice.

## Decision 3: conformal calibration is kept, with its limits stated

Per-quantile, per-horizon additive offsets, fitted on the two weeks between the
fitted data and the origin. Measured on in-stock days, pooled over three folds:

| Quantile asked for | Share of days demand landed at or below it | After calibration |
|---|---|---|
| 10% | 17.3% | 14.5% |
| 50% | 62.9% | 61.8% |
| 80% | 88.4% | 89.5% |
| 90% | 95.0% | 95.9% |
| 95% | 97.7% | 98.3% |

The 80% interval improves from 77.8% coverage to 81.7%, which is the interval a
reorder policy reads, so calibration is kept. It is not a fix for the rest. The low
quantiles stay far too high: 17.3% of days land at or below a level that should hold
10% of them, and calibration moves that to 14.5% without closing it. Demand that is
zero on a large share of days has no meaningful 10th percentile to find, and an
additive offset cannot invent one. The upper quantiles, already slightly
conservative, are pushed further out.

A two-week calibration window was chosen over one: one week is 350,000 rows but only
seven distinct days, so a single quiet or busy week moves every offset.

## Decision 4: hierarchical reconciliation is not kept

MinT with a diagonal weight matrix, reconciling each store-product series to a
directly forecast store-and-category total, with the weights taken from each
series' squared error on the held-out calibration window. One fold, 2024-06-19 to
2024-06-25, 350,000 forecasts, of which 9.0% of the forecast mass moved:

| | Before | After |
|---|---|---|
| WAPE, days the shelf stayed full (145,127) | **32.6%** | 34.3% |
| WAPE, days a stockout touched (204,873) | 37.8% | **36.9%** |
| Disagreement between the two levels | 9.3% | 0.002% |

Reconciliation does what it claims — the series forecasts and the category totals
stop contradicting each other, from 9.3% apart to 0.002% — but it does not make the
forecasts better. It helps the stockout subset by 1.0 point and costs the in-stock
subset 1.6. It is not in the pipeline.

The code and its tests stay, and `fresh reconcile` re-runs exactly the comparison
above, so this is a measured rejection rather than an assertion. If Phase 5 finds
that a plan which adds up is worth a small accuracy cost, the machinery is there.

## What the model is actually using

Gain importance of the median model: average demand over the last 28 days (31.1%)
and the last 14 days (30.0%) carry nearly two thirds of it, then the day's discount
(6.1%), the quietest of the last seven days (4.7%), the last 7 days' average (3.0%),
the series' average on this weekday (2.9%) and the weekday itself (2.7%). This is a
recent-level-and-trend model with a discount adjustment, and it is worth saying so
plainly rather than implying the 37 features are all doing work.

## Consequences

- One global model per quantile, five quantiles, for all 50,000 series. ETS and TSB
  are scored every run on their own subsets as a standing check that this still
  holds, and are not used to forecast.
- Both ablation arms are fitted every run and both are written to
  `data/parquet/forecasts/`, so Phase 5 prices the choice in money rather than
  inheriting it.
- The headline accuracy number for the project is **33.3% WAPE on in-stock days and
  36.8% on stockout days, against 49.5% for the weekday rule of thumb**, and any
  claim about recovery improving the forecast is stated per subset or not at all.
- Reconciliation is available and off.

## Limitations

- Three folds inside 90 days is what the data allows, and they share most of their
  training history, so the folds are not independent.
- The bias of each arm is not stable across windows. On the backtest the
  recorded-sales arm is 2.9% low and the recovered arm 9.3% high; on the evaluation
  week they are 11.2% low and 1.8% low. Bias should be read as a direction, not a
  constant to correct for.
- Scoring on stockout days compares a forecast against a recovery estimate, not
  against observed demand. The comparison between the two arms is still fair — both
  face the same estimate — but the level of the error on that subset carries the
  recovery's own error inside it.
- Error by horizon cannot be read as an effect of distance. Every fold stands on the
  same weekday, so each horizon lands on a fixed day of the week, and the two are
  mixed together: all six models peak five days out rather than seven. Separating
  them needs origins on every weekday, which 90 days does not allow at three
  non-overlapping folds. The reorder engine should read the horizon matching its
  lead time, not the average.
