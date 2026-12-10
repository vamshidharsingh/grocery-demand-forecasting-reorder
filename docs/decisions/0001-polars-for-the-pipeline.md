# 1. Polars for the pipeline, DuckDB for ad-hoc questions

**Status:** accepted, 2026-12-10

The pipeline handles 4.5M rows each carrying two 24-element arrays. Polars reads the
whole training split and derives every column in about 6 seconds on a 16 GB laptop,
with list operations (`list.get`, `list.slice`, `list.sum`) that work on the hourly
arrays natively. Pandas would need either an explode to 108M rows or object-dtype
columns of Python lists, and both are slower and heavier than the file itself.

Lazy scanning also means a city-sized slice never materialises the whole split, which
is what keeps the demo deployment inside a free tier's memory.

DuckDB is kept for ad-hoc SQL while exploring. It is not in the pipeline.

Pandas stays as a transitive dependency because pandera and LightGBM want it. It is
not used for data handling in `fresh/`.
