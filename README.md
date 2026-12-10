# Fresh Grocery Demand Forecasting and Reorder Engine

Recovers the grocery demand that stockouts hide, forecasts it as a range rather than
a single number, and turns that into daily reorder quantities for perishable goods.

> **Status: Phase 1 of 8 complete** — data contract, verification and exploration.
> Demand recovery, forecasting, the reorder engine, the stock simulator, the API and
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
| 2. Demand recovery | Intraday-profile and censored-likelihood methods, chosen by a masking test | Next |
| 3. Probabilistic forecasting | Baselines, LightGBM quantile model, conformal intervals, rolling-origin backtest | |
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

This changes the plan for Phase 3. Croston and TSB were going to carry the
intermittent series; those series are 3.1% of the total and 2.0% of the volume. The
global model matters far more than the intermittent-demand specialists here, and the
README will say so when the numbers arrive. Classified on raw sales, so these are
recomputed on recovered demand in Phase 2.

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

## Project structure

```
fresh/
  config.py      Typed config from configs/*.yaml. No magic numbers elsewhere
  data.py        Checksummed download from Hugging Face
  prepare.py     Raw parquet to the curated daily table, one file per city
  schema.py      The data contract: pandera for columns, polars for structure
  classify.py    Syntetos-Boylan demand classes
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
tests/           42 tests on a synthetic fixture, so CI never downloads the dataset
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
