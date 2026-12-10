# 3. The annotated trading window is 16 hours, not 17

**Status:** accepted, 2026-12-10

`stock_hour6_22_cnt` reads like a count over hours 6 to 22 inclusive, which would be
17 hours. It is not. On all 4,500,000 training rows the column equals the number of
out-of-stock hours at indices **6 to 21**, a 16-hour window: the end is exclusive.
Reading it as 17 hours matches only 61.7% of rows.

The same check settled the polarity: `hours_stock_status` uses **1 for out of stock**.
Reading 1 as in-stock matches the count column on 2.2% of rows, against 100% the
other way.

Both are asserted in `tests/test_config.py` and re-checked by `fresh data validate`
on every run, because an off-by-one here silently biases every recovered demand
estimate and nothing downstream would look wrong.

A separate consequence: hourly stock status is published for all 24 hours and is just
as informative outside the annotated window (2.8% of out-of-stock hours there record
a sale, against 2.9% inside). Since 4.8% of daily sales fall outside hours 6-21,
recovery reads all 24 hours of status, while the headline stockout rates are reported
on the 16-hour window to stay comparable with the dataset's own annotation.
