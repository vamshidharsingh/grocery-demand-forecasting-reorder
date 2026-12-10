# Data card

## Source

**FreshRetailNet-50K**, published by Dingdong Inc.

- Hugging Face: [`Dingdong-Inc/FreshRetailNet-50K`](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)
- Licence: **CC BY 4.0**. Commercial and non-commercial use permitted with attribution.
- Paper: [arXiv:2505.16319](https://arxiv.org/abs/2505.16319)
- Version 1.0, released 8 May 2025. Pulled at revision `main`.

```
@article{2025freshretailnet-50k,
  title={FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset for
         Latent Demand Recovery and Forecasting in Fresh Retail},
  author={Yangyang Wang and Jiawei Gu and Li Long and Xin Li and Li Shen and
          Zhouyu Fu and Xiangjun Zhou and Xu Jiang},
  year={2025}, eprint={2505.16319}, archivePrefix={arXiv}, primaryClass={cs.LG}
}
```

The raw files are not committed. `fresh data pull` downloads them and checks them
against the SHA256 recorded in `configs/data.yaml`, so a silent upstream change
cannot slip into the reports.

| File | Rows | Size | SHA256 (first 16) |
|---|---|---|---|
| `data/train.parquet` | 4,500,000 | 101 MB | `6706832db892bbae` |
| `data/eval.parquet` | 350,000 | 8 MB | `1b118840664280c6` |

## What it covers

| | Train | Eval |
|---|---|---|
| Store-product series | 50,000 | 50,000 (the same series) |
| Days per series | 90 | 7 |
| Dates | 2024-03-28 to 2024-06-25 | 2024-06-26 to 2024-07-02 |
| Stores | 898 | 898 |
| Cities | 18 | 18 |
| Products | 865 | 865 |
| Categories (level 1 / 2 / 3) | 32 / 84 / 233 | same |
| Management groups | 7 | 7 |
| Days with at least one stockout hour | 44.3% | 41.0% |
| Trading hours out of stock | 19.9% | 18.1% |

Every series covers every date in its split. No duplicates, no gaps.

## Verified against the data, not taken on trust

Each of these was checked on all 4.5M training rows. Three of them contradict the
obvious reading of the field names, and getting any of them wrong would shift every
recovered demand estimate.

| Claim | What the data says |
|---|---|
| `hours_stock_status` polarity | **1 means out of stock.** The inverted reading matches `stock_hour6_22_cnt` on 2.2% of rows; this one matches on 100%. |
| `stock_hour6_22_cnt` window | Counts hours **6 to 21 inclusive, a 16-hour window**. The name reads like 6 to 22, but the end is exclusive. Matches on 100% of rows. |
| Hourly sales sum to the daily total | Holds exactly, to floating point (max error 1.4e-14). |
| Product count | **865**, not the 863 quoted in some descriptions. |
| Stockout share | The widely quoted "about 20%" is the share of **trading hours**, 19.9%. The share of **days** touched by a stockout is more than twice that, 44.3%. |
| Sales outside the annotated window | 4.8% of daily sales fall outside hours 6-21, and hourly stock status is just as informative there. Recovery reads all 24 hours. |
| Out-of-stock hours with sales | 2.9% of out-of-stock hours still record a sale, because the flag means the shelf was empty for **part** of the hour. Those hours are censored, not zero. |
| `holiday_flag` | Weekends plus six real public holidays (4-5 April, 1-3 May, 10 June 2024). It is ~84% collinear with weekday, so its own signal is those six dates. |
| `discount` | A price multiplier: 1.0 is full price, 0.9 is 10% off. 34 rows sit above 1.0, which is a price **rise**. 16,039 rows (0.36%) are exactly 0.0, read as missing rather than free. |

## Known gaps, and what this project does about them

- **Sales are globally normalized.** Every quantity is multiplied by an undisclosed
  coefficient. There is no honest conversion to units or money, so everything in this
  project is in "normalized units" and every cost is a **ratio**, never a currency.
- **No price, cost, inventory, lead time, shelf life or case pack.** All of these are
  assumptions and all of them live in `configs/supply.yaml`, labelled as assumptions
  in the dashboard and the README.
- **97 days of history.** Yearly seasonality cannot be modelled or tested. Weekly
  pattern, promotions and holidays are what the data can support.
- **Weather columns are observed actuals.** Using them for a future day assumes a
  perfect forecast, which is leakage. The default model runs without weather; results
  with and without are reported side by side.
- **`discount` and `activity_flag` are treated as known in advance**, on the grounds
  that a retailer plans its own promotions. This is an assumption, not a fact about
  the data.
- **The evaluation truth is itself censored.** 41% of eval days contain a stockout
  hour, so their recorded sales are a floor on demand. Scoring is done primarily on
  in-stock days, with censored days reported separately.
- **Ids are encoded.** Cities, stores, categories and products are integers with no
  published names, so no category can be described by the goods it holds.

## Privacy

The dataset contains no personal data. Stores, cities and products are encoded
integers. Sales are aggregated and normalized.
