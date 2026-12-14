# 0010 — Tuning the dial before the model

Status: accepted
Date: 2026-12-14
Phase: 6 of 8

ADR 0009 ended with an instruction: the service level should be the first thing
tuned, not the model. This phase acts on it. Three layers were tuned against
simulated cost on the three rolling-origin folds, in descending order of what they
were expected to be worth, and the evaluation week was read once afterwards.

Every number below comes from `fresh tune`, written to
`reports/tables/tuning_facts.json`, `tuning_trials_*.csv` and `tuning_summary.csv`,
and tracked run by run in MLflow.

## Decision 1 — the objective is simulated cost, and the folds are what it is measured on

The brief asked for simulated total cost as the objective, with pinball loss as a
fallback. Cost is used for all three layers; pinball loss is logged beside it for
the model layer so the two can be compared rather than argued about.

**Tuning reads the three rolling-origin folds and nothing else.** The evaluation
week is read once, by `fresh confirm`, after the settings are fixed, and nothing
re-tunes on what it says. This is enforced rather than remembered: `confirm` reads
the settings out of `tuning_facts.json` rather than taking them as arguments, so an
evaluation number cannot be quoted for a setting that was never written down as a
decision first.

Folds are pooled on the underlying sums — total cost over total demand — not by
averaging each fold's rate. The three weeks carry different amounts of demand and
averaging the ratios would weight a quiet week like a busy one. Same rule the
backtest pools under.

## Decision 2 — the prerequisite: the simulator can now address a fold

Tuning on the folds was not possible when this phase started, for two reasons both
in code rather than in data. The CLI only knew the split names in `configs/data.yaml`,
so a fold name was rejected. And `build_stream` took its simulated days from the head
of the recovered split, which for a fold meant driving the shelf through late March
against a forecast made for a week in June — a bug that would have produced numbers
rather than an error.

The simulated days now come from the forecast set's own `date` column. Two filters
came with it: the mean daily demand that sets the order cap and the safety-stock
policy is cut at the day the simulated week opens, and so is the week of recorded
sales the rule-of-thumb baseline reads. For the evaluation week both are no-ops, and
the Phase 5 facts file is byte-identical before and after the change. For a fold
they are the difference between a fair test and a leak.

## Decision 3 — what is a dial and what is a fact

The three layers, in the order they were run:

1. **The service level.** No retraining, one simulator run per trial. 60 trials per
   policy, about a second each.
2. **The supply parameters that are really choices** — the case pack and the order
   cap. Also no retraining: neither changes the order-up-to level, both are applied
   to the gap between the level and the stock position, so the expensive half of the
   work is computed once per policy and only the shelf is re-run. 40 trials per
   policy.
3. **The LightGBM hyperparameters.** Five quantile models refitted per fold per
   trial. This is the expensive layer and its budget is small and stated.

**Shelf life and lead time were deliberately not tuned.** They are physical facts
about a product and its supplier rather than something a grocer picks, so sweeping
them is sensitivity analysis and fitting them to an outcome would be fitting an
assumption to the answer it is supposed to constrain. The case pack is a choice — a
buyer picks a pack size when the item is set up — and the order cap is a control a
planner sets, so both are tuned.

## What the service level was worth

Pooled over the three folds. "Tuned" is the cheapest setting inside the part of the
forecast distribution Phase 3 validated; see Decision 4 for what that excludes.

| Policy | Ships at | Tuned | Setting | Saving |
|---|---|---|---|---|
| Order last week's sales | 0.1448 | 0.1413 | × 1.141 | 2.4% |
| Average forecast plus safety stock | 0.1587 | **0.0893** | −0.260 days | **43.8%** |
| Newsvendor on recorded sales | 0.1105 | 0.0941 | quantile 0.522 | 14.8% |
| Newsvendor on recovered demand | 0.1426 | 0.0950 | quantile 0.501 | 33.4% |

Turning one dial takes 43.8% off the cost of the best policy, and the policy it does
that to is the one that reads no quantile at all. ADR 0009 predicted the size of
this from the evaluation week; the folds confirm it on three weeks the tuning had
not seen when the prediction was made.

**The ranking is unanimous across the folds, which the pooled number alone would not
tell you.** The average-plus-safety policy is the cheapest of the four in every one
of the three weeks: 0.0966 against 0.1021 and 0.1064 in fold 1, 0.0907 against
0.0954 and 0.0981 in fold 2, 0.0819 against 0.0864 and 0.0828 in fold 3.

That check matters because **the folds disagree with each other by more than the
policies do.** The spread between the cheapest and dearest fold is 15% to 17% of the
pooled cost for the three forecast policies, while the gap between the best and
second-best policy is 5%. A pooled ranking across three weeks that happens to agree
in all three is worth something; the absolute level is a property of these three
weeks.

## Decision 4 — the search goes below the trusted floor, and says so

Phase 3 measured this model's lower tail as badly calibrated: the 10% quantile
should sit above 10% of outcomes and sits above 17.3%, conformal calibration moves
that to 14.5% and no further. `TRUSTED_QUANTILE_FLOOR = 0.5` records the line.

The search was allowed below it anyway. Stopping it at 0.5 would have reported 0.5
as the optimum and hidden the fact that the curve is still falling there. Running it
and labelling the trials is the honest version, and it produced the clearest result
in this ADR:

- The newsvendor on recovered demand has a genuine interior minimum at **quantile
  0.330, costing 0.0899**, with cost rising monotonically on both sides. It is not
  an artefact of where the search range stops.
- At the floor, quantile 0.5007, it costs **0.0950 and is still falling**. The
  constrained optimum is the constraint, not an optimum. The cheapest *trustworthy*
  newsvendor setting is "as low as we are allowed to go".

So the recovered-demand newsvendor's real optimum sits outside the part of the grid
this project has validated, and any number quoted from there is an extrapolation.

**It does not matter, which is the useful part.** The average-plus-safety policy
costs 0.0893 — cheaper than the newsvendor's *unconstrained* optimum of 0.0899, and
it reaches that by summing the median column and subtracting a quarter of a day's
demand. It never reads between two fitted percentiles, so the calibration finding
simply does not apply to it.

**If the fancy thing does not beat the simple one, keep the simple one.** That is
now the fifth time this project has reached that conclusion, after the Tobit
recoverer, ETS, TSB and MinT reconciliation. It is also the answer ADR 0009
suggested would be the honest one, reached by measurement rather than by assertion.

A negative safety stock reads oddly and is worth saying plainly: ordering up to a
quarter of a day *below* the median two-day forecast is right here because the shelf
is re-ordered daily and carries surplus into tomorrow, so the order-up-to level is
not the only thing standing between the shelf and an empty one. It is the same
effect that makes the newsvendor formula over-order, seen from the other side.

## What the case pack and the order cap were worth

Each policy was tuned at its own service level from the layer above. The pack search
ran from 0.1 to 2.0 and the order cap from 1.5 to 8 times mean daily demand.

| Policy | Case pack | Order cap | Cost | Saving |
|---|---|---|---|---|
| Order last week's sales | 1.162 | 3.10× | 0.1394 | 1.4% |
| Average forecast plus safety stock | 0.633 | 6.99× | **0.0873** | 2.2% |
| Newsvendor on recorded sales | 0.656 | 6.08× | 0.0918 | 2.5% |
| Newsvendor on recovered demand | 0.312 | 6.81× | 0.0862 | 9.3% |

Phase 4 found the shipped pack of 1.0 settles 94.1% of order quantities by itself,
so this layer was expected to matter and it does — but far less than the service
level, and the direction is consistent: every forecast policy wants a *smaller* pack
than it ships with, because a pack that is most of a day's demand forces the order up
regardless of what the policy asked for.

**That table cannot be read as a ranking, and reading it as one would be the trap in
this layer.** The case pack is one number for the whole shelf. A policy that is
cheapest at a pack of 0.31 and another that is cheapest at 0.63 are not two options
to choose between; they are two different supply chains. Scored at a *common* pack,
with each policy still at its own tuned service level:

| Policy | At pack 0.633 | At pack 1.0 (ships today) |
|---|---|---|
| Order last week's sales | 0.1439 | 0.1413 |
| Average forecast plus safety stock | **0.0874** | **0.0893** |
| Newsvendor on recorded sales | 0.0918 | 0.0941 |
| Newsvendor on recovered demand | 0.0883 | 0.0950 |

The winner does not move: the average-plus-safety policy is cheapest at both packs.
The *second* place does move — the recovered-demand newsvendor is behind the
recorded-sales one at a pack of 1.0 and ahead of it at 0.633 — which is worth
recording as a reason not to quote a two-way comparison at a single pack.

`reports/tables/tuning_pack_crosscheck.csv` holds the comparison and
`tuning_facts.json` records whether the ranking was stable, so the claim is checked
on every run rather than asserted once.

**The pack is not adopted.** Changing it means renegotiating how the product is
bought, which is a procurement decision rather than a setting this system can turn.
It is reported as what it is: a 2.2% saving available to whoever can make that call,
measured rather than guessed.

## What the model was worth

Eight trials, each refitting five quantile LightGBM models on each of the three
folds and pricing the orders they produce through the same shelf. That is about
three minutes a fold, so the budget is small and is stated rather than inferred:
**this layer is a sanity check on whether model capacity is the binding constraint,
not an exhaustive search.** Trial 0 is the shipped configuration, so the study's own
best value answers the question directly.

| | Shipped | Best trial |
|---|---|---|
| `num_leaves` | 63 | 43 |
| `learning_rate` | 0.08 | 0.0233 |
| `n_estimators` | 400 | 400 |
| `min_child_samples` | 50 | 162 |
| `colsample_bytree` | 0.8 | 0.685 |
| `subsample` | 0.8 | 0.781 |
| Simulated cost | 0.08926 | **0.08829** |
| Pinball loss | 0.1223 | **0.1201** |

**Tuning the model is worth 1.1%, against the service level's 43.8%.** It is a real
improvement and it is kept, but it is a fortieth of the saving from the layer above
it, and it cost roughly five hundred times as much compute to find.

Two things are worth recording beyond the headline.

**The two objectives agreed.** Simulated cost and pinball loss ranked the eight
trials identically, best and worst alike. The brief allowed pinball loss as a
fallback objective for this layer and the fallback would have chosen the same
configuration. That is reassuring rather than redundant: it means the expensive
objective is not being driven by simulator quirks, and it is a result that could
easily have gone the other way, because an accuracy metric does not know that the
two errors cost different amounts.

**The direction of the improvement is the Phase 3 finding again.** Every parameter
moved towards *less* model: fewer leaves, a third of the learning rate, three times
the minimum leaf size. The search did not want more capacity, it wanted more
regularisation. Phase 3 measured that two rolling means carry 61.1% of this model's
gain, which is a recent-level model with a discount adjustment; there was not much
structure left for extra capacity to find, and the search agrees.

**This row does not stack on the one above it.** The model trials were priced at the
case pack that ships, not at the pack the supply layer chose, so it is a controlled
comparison against the shipped model under identical settings rather than a fourth
rung. `tuning_summary.csv` carries a `measured_against` column saying so for every
row, and the ladder figure shows only the rows that compose.

## The one evaluation read

Settings fixed, then the evaluation week opened once: 50,000 store-products over
2024-06-26 to 2024-06-30.

| Policy | Ships at | Tuned | Saving | Fill rate | Waste |
|---|---|---|---|---|---|
| Order last week's sales | 0.1450 | 0.1423 | 1.9% | 93.18% | 4.74% |
| **Average forecast plus safety stock** | 0.1464 | **0.0840** | **42.6%** | 96.97% | 1.85% |
| Newsvendor on recorded sales | 0.1035 | 0.0879 | 15.1% | 96.63% | 2.02% |
| Newsvendor on recovered demand | 0.1382 | 0.0886 | 35.9% | 98.04% | 2.80% |

The tuning held on all four policies, and the winner on the folds is the winner on
the held-out week. The sizes transferred too: 43.8% on the folds against 42.6% on
the evaluation week for the recommended policy.

**The strongest evidence in this ADR is a coincidence that is not one.** ADR 0009
swept the evaluation week directly and found the average-plus-safety policy cheapest
at −0.25 days, costing 0.0840. Phase 6 fitted −0.260 days on three earlier weeks,
never touching the evaluation week, and lands on 0.0840. A setting fitted on June
transferred to a week it had not seen, onto the minimum an independent sweep of that
week had already found. Two different procedures, same answer.

Nothing was re-tuned after this table was produced. That is the claim this phase
most needs to be believed on, so it is enforced rather than promised: `confirm`
reads its settings out of `tuning_facts.json` and refuses to run at all if no tuning
run has written them down.

## What this does not establish

- **One service level for all 50,000 series.** A per-category or per-demand-class
  setting is the obvious next thing to try. It is not tried here, and the category
  ids are encoded integers with no published names, so such a setting could be
  fitted but not explained to a buyer.
- **The folds disagree with each other by more than the policies do**, 15% to 17% of
  the pooled cost against a 5% gap between the best two policies. The ranking is
  reported because it holds in all three folds individually. The absolute level is a
  property of these three weeks.
- **Eight trials is not a hyperparameter search.** It is enough to say that capacity
  is not the binding constraint and not enough to say that no configuration would do
  better.
- **The tuned case pack is reported, not adopted.** Changing it is a procurement
  decision rather than a setting this system can turn.
- **Everything inherits Phase 5's limits**: five days from one forecast origin, one
  week of one dataset, recovered demand as the simulated truth at 26.8% measured
  error, and cost ratios that are assumptions in `configs/supply.yaml` rather than
  measurements. The ranking at a matched fill rate does not depend on those ratios;
  the tuned settings depend on them entirely.
- **The tuned service level is fitted to these cost ratios.** Change the ratio
  between a stockout and a write-off and the right setting moves. That is a feature
  — it is why the dashboard exposes it — but a number tuned against an assumption
  should never be quoted as if it were measured.
