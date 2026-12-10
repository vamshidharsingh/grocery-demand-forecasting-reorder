# 2. Hourly arrays stay as list columns

**Status:** accepted, 2026-12-10

The obvious move is to explode `hours_sale` and `hours_stock_status` into a long
table of one row per store-product-hour. That is 4.5M x 24 = 108M rows for the
training split alone, several GB on disk, and slow to scan.

Only demand recovery needs hour-level detail, and it needs it one slice at a time.
Everything else — classification, features, forecasting, the reorder engine, the
simulator — works on daily aggregates.

So the curated table keeps the two arrays as parquet list columns and adds the daily
summaries derived from them (`oos_hours_trading`, `in_stock_share_trading`,
`last_in_stock_hour`, `hours_empty_at_close`). The whole curated training split is
90 MB. Recovery explodes one city or category at a time.

Where a figure needs an hour-of-day aggregate, it reads 24 `list.get(h)` expressions
in a single pass rather than exploding. Same answer, a fraction of the memory.
