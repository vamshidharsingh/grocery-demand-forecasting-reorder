# Fresh Grocery Demand Forecasting and Reorder Engine

Recovers the grocery demand that stockouts hide, forecasts it as a range rather than
a single number, and turns that into daily reorder quantities for perishable goods.

> **Status: Phase 2 of 8 complete** — data contract, verification, exploration and
> demand recovery. Forecasting, the reorder engine, the stock simulator, the API and
> the dashboard follow. This README carries only numbers produced by a run, so the
> headline business result appears once the simulator has produced one.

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
| 1. Data contract and exploration | Checksummed download, curated parquet, 15-rule contract, exploration figures, demand classification | Done |
| 2. Demand recovery | Intraday-profile and censored-likelihood methods, chosen by a masking test | Done |
| 3. Probabilistic forecasting | Baselines, LightGBM quantile model, conformal intervals, rolling-origin backtest | Next |
| 4. Reorder engine | Newsvendor critical ratio, FIFO age batches, lead time, case packs | |
| 5. Inventory simulator | Four policies on one demand stream, waste against fill rate | |
| 6. Tuning | Optuna on simulated cost, tracked in MLflow | |
| 7. API and dashboard | FastAPI plus a Streamlit dashboard | |
| 8. Deployment | Precomputed demo slice, Docker image, live URL | |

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
Croston and TSB are built in Phase 3 for completeness, but the effort goes into the
global quantile model.*

### What recovery cannot do

170,717 training days had no stock at any hour. There is nothing to scale up, so
those days fall back to the series' own fully stocked level; the masking test
measures that case directly at 43.6% error. The test days are also quieter than the
days recovery is used on, because only fully in-stock days can be masked. These
numbers rank the methods; they do not estimate production error.

## Run it

```bash
make install
```

```bash
make all
```

`make all` goes from a clean checkout to the reports: install, download, prepare,
validate, explore, lint, type check, test. The download is 115 MB and the full
pipeline fits in 16 GB of RAM.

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
  eda.py         Exploration figures and tables
  charts.py      Shared figure style
  cli.py         The `fresh` command line
configs/
  data.yaml      Source, checksums, hour windows, classification cut points
  supply.yaml    Shelf life, lead time, case packs and relative costs. All assumptions
docs/
  data_card.md   Source, licence, verified facts and known gaps
  decisions/     Short records of the real choices and why
reports/
  validation/    The data contract's output
  figures/       Figures used here and in the dashboard
  tables/        Numbers behind the figures, as CSV and JSON
tests/           67 tests on a synthetic fixture, so CI never downloads the dataset
```

## Data

[FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)
by Dingdong Inc, licensed **CC BY 4.0**, paper [arXiv:2505.16319](https://arxiv.org/abs/2505.16319).
50,000 store-product series across 898 stores, 18 cities and 865 perishable products,
28 March to 2 July 2024. Raw files are not committed; `fresh data pull` fetches them
and verifies their SHA256. Full detail in [`docs/data_card.md`](docs/data_card.md).

## Tech stack

Python 3.12, polars, pandera, LightGBM, statsforecast, Optuna, MLflow, FastAPI,
Streamlit, typer, pydantic. Tooling: uv, ruff, mypy, pytest, GitHub Actions.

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

## Author

**Vamshidhar Singh**

[GitHub @vamshidharsingh](https://github.com/vamshidharsingh) · [LinkedIn](https://www.linkedin.com/in/vamshidhars1/)
