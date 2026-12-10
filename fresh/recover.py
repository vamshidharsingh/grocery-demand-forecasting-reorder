"""Undo stockout censoring: recover the demand an empty shelf hid.

Recorded sales are `min(demand, what was on the shelf)`. On 44.27% of store-product
days in the training split the shelf ran empty for at least one trading hour, so the
sales column is a floor on demand rather than demand itself. A forecaster trained on
it learns to want less stock than shoppers wanted, and the error is worst on the busy
days: mean recorded sales *peak* 52% above a fully stocked day at two out-of-stock
hours before collapsing 95% below it at sixteen.

Two recoverers are built here and a masking test chooses between them.

**Profile** learns each series' share of daily sales by hour from its fully in-stock
days, then scales a censored day's in-stock hours up by the profile mass the stockout
removed. It is a ratio estimator and assumes the shape of a day does not change when
the shelf empties.

**Tobit** treats each hour as a censored observation of a latent normal demand and
fits by maximum likelihood, pooled at category level. An out-of-stock hour is
right-censored at the sales it did record; an in-stock hour with no sales is
left-censored at zero, which is the ordinary Type I Tobit reading and the only way to
handle the overnight hours without pretending a zero is a measurement.

Both read all 24 hours of `hours_stock_status`, not the 16 the dataset annotates:
4.81% of daily sales fall outside 06:00-21:00 and an out-of-stock hour there records
a sale just as often as one inside (2.83% against 2.92%), so the unannotated hours
are censored in the same way and carry the same information.

Neither method can see demand on a day that never had stock, and neither claims to.
Recovered demand is floored at what was recorded and capped at a multiple of it, so
recovery never argues a shelf sold less than it did.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy import optimize, stats

from fresh import logs
from fresh.config import DataConfig, RecoveryConfig, data_config, settings

log = logs.get("recover")

HOURS = 24
Method = Literal["profile", "tobit"]
METHODS: tuple[Method, ...] = ("profile", "tobit")
# How the "do nothing" arm is labelled wherever methods are compared.
BASELINE_LABEL = "none"

FitColumns = ("series_id", "first_category_id", "hours_sale", "hours_stock_status")
_FLOAT = np.float64

# Floors that keep a log or a division defined. They are numerical guards, not
# modelling choices: every one of them sits far below any value the data produces.
_TINY = 1e-12
_MIN_SIGMA = 1e-6


def _arrays(frame: pl.DataFrame) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Hourly sales and out-of-stock flags as (rows, 24) arrays.

    Read as fixed-width arrays rather than exploded: 4.5M rows by 24 hours is 108M
    rows as a long table and several GB, against 48 MB a city as a matrix.
    """
    sale: NDArray[np.float64] = np.asarray(hour_matrix(frame["hours_sale"]), dtype=_FLOAT)
    oos: NDArray[np.bool_] = np.asarray(hour_matrix(frame["hours_stock_status"]), dtype=np.bool_)
    return sale, oos


def hour_matrix(column: pl.Series) -> NDArray[np.generic]:
    """A 24-wide column as a dense matrix, whether it is stored as a list or an array."""
    fixed = column if isinstance(column.dtype, pl.Array) else column.list.to_array(HOURS)
    return np.asarray(fixed.to_numpy())


def as_float(value: object) -> float:
    """A polars scalar as a float. Its element type is a wide union to a type checker."""
    return float(cast(float, value))


def as_int_array(column: pl.Series) -> NDArray[np.int64]:
    return np.asarray(column.to_numpy(), dtype=np.int64)


def window_mask(config: DataConfig) -> NDArray[np.bool_]:
    mask = np.zeros(HOURS, dtype=np.bool_)
    mask[list(config.recover_hour_range)] = True
    return mask


@dataclass
class _SampleRows:
    """Raw hourly rows held back from the fit pass for the censored likelihood.

    Kept unscaled, because the demand level each row is divided by is only known
    once every chunk has been counted. That keeps the whole fit to one read.
    """

    sale: NDArray[np.float64]
    oos: NDArray[np.bool_]
    series: NDArray[np.int64]


@dataclass
class ProfileFit:
    """Per-series intraday shape and demand level, each shrunk to its category.

    `lookup` maps a series id straight to a row. The last row is a global fallback
    for a series the fit never saw, so transform needs no branching.
    """

    window: NDArray[np.bool_]
    profile: NDArray[np.float64]  # (rows, 24), sums to 1 over the window
    level: NDArray[np.float64]  # (rows,), mean daily demand on a clean day
    clean_days: NDArray[np.int64]  # (rows,)
    lookup: NDArray[np.intp]  # series_id -> row
    fallback_row: int

    def rows_for(self, series_id: NDArray[np.int64]) -> NDArray[np.intp]:
        inside = (series_id >= 0) & (series_id < self.lookup.size)
        rows = np.full(series_id.shape, self.fallback_row, dtype=np.intp)
        rows[inside] = self.lookup[series_id[inside]]
        return rows


@dataclass
class TobitFit:
    """Category-by-hour censored-normal parameters on the demand-level scale.

    Demand is divided by the series' own level before fitting, so a category pools
    the *shape* of its series rather than their size and a thin series borrows the
    category's censoring structure without inheriting its volume.
    """

    mu: NDArray[np.float64]  # (rows, 24)
    sigma: NDArray[np.float64]  # (rows, 24)
    # False where neither the cell nor the pooled fit had enough uncensored hours to
    # estimate two parameters. Those hours are recovered by the profile method
    # instead, which needs no per-hour fit, rather than by made-up parameters.
    usable: NDArray[np.bool_]  # (rows, 24)
    category_row: dict[int, int]
    fallback_row: int

    def rows_for(self, category: NDArray[np.int64]) -> NDArray[np.intp]:
        return np.array(
            [self.category_row.get(int(c), self.fallback_row) for c in category],
            dtype=np.intp,
        )


def _accumulate(
    chunks: Iterable[pl.DataFrame],
    config: DataConfig,
    rng: np.random.Generator,
) -> tuple[dict[str, NDArray[np.float64]], list[_SampleRows]]:
    """One pass over the split: per-series sums, plus a sample held for the Tobit.

    The Tobit needs demand levels, which are only known once every chunk has been
    seen, so the sampled rows are kept as raw hourly arrays and rescaled afterwards.
    That keeps the whole fit to a single read of the parquet files.
    """
    recovery = config.recovery
    window = window_mask(config)
    totals: dict[str, dict[int, float]] = {}
    hour_sums: dict[int, NDArray[np.float64]] = {}
    counts: dict[str, dict[int, float]] = {"clean_days": {}, "days": {}}
    category_of: dict[int, int] = {}
    sample: list[_SampleRows] = []

    for key in ("clean_total", "observed_total"):
        totals[key] = {}

    for chunk in chunks:
        if chunk.is_empty():
            continue
        sale, oos = _arrays(chunk)
        series = chunk["series_id"].to_numpy().astype(np.int64)
        category = chunk["first_category_id"].to_numpy().astype(np.int64)
        in_window_sale = sale * window
        day_total = in_window_sale.sum(axis=1)
        # Clean over the recovery window, not the 16 annotated hours: a day that was
        # in stock all day for 06:00-21:00 but empty at 23:00 is still censored.
        clean = ~(oos & window).any(axis=1)

        frame = pl.DataFrame(
            {
                "series_id": series,
                "category": category,
                "total": day_total,
                "clean": clean,
            }
        )
        grouped = frame.group_by("series_id").agg(
            pl.first("category").alias("category"),
            pl.len().alias("days"),
            pl.col("clean").sum().alias("clean_days"),
            pl.col("total").sum().alias("observed_total"),
            pl.col("total").filter(pl.col("clean")).sum().alias("clean_total"),
        )
        for row in grouped.iter_rows(named=True):
            sid = int(row["series_id"])
            category_of.setdefault(sid, int(row["category"]))
            counts["days"][sid] = counts["days"].get(sid, 0.0) + float(row["days"])
            counts["clean_days"][sid] = counts["clean_days"].get(sid, 0.0) + float(
                row["clean_days"]
            )
            totals["observed_total"][sid] = totals["observed_total"].get(sid, 0.0) + float(
                row["observed_total"]
            )
            totals["clean_total"][sid] = totals["clean_total"].get(sid, 0.0) + float(
                row["clean_total"]
            )

        # Hourly sums over clean days only. A censored day's shape is the thing being
        # measured against, so it cannot be part of the reference.
        if clean.any():
            clean_sale = in_window_sale[clean]
            clean_series = series[clean]
            order = np.argsort(clean_series, kind="stable")
            sorted_series = clean_series[order]
            edges = np.flatnonzero(np.diff(sorted_series)) + 1
            for part in np.split(order, edges):
                sid = int(clean_series[part[0]])
                block = clean_sale[part].sum(axis=0)
                if sid in hour_sums:
                    hour_sums[sid] += block
                else:
                    hour_sums[sid] = block

        take = min(
            chunk.height,
            max(
                int(np.ceil(chunk.height * recovery.tobit_sample_fraction)),
                min(chunk.height, recovery.tobit_sample_floor_rows),
            ),
        )
        if take < chunk.height:
            picked = rng.choice(chunk.height, size=take, replace=False)
            sample.append(_SampleRows(sale[picked], oos[picked], series[picked]))
        else:
            sample.append(_SampleRows(sale, oos, series))

    if not counts["days"]:
        raise ValueError("nothing to fit: every chunk was empty")

    ids = np.array(sorted(counts["days"]), dtype=np.int64)
    stacked = {
        "series_id": ids.astype(_FLOAT),
        "category": np.array([category_of[int(i)] for i in ids], dtype=_FLOAT),
        "days": np.array([counts["days"][int(i)] for i in ids], dtype=_FLOAT),
        "clean_days": np.array([counts["clean_days"][int(i)] for i in ids], dtype=_FLOAT),
        "observed_total": np.array([totals["observed_total"][int(i)] for i in ids], dtype=_FLOAT),
        "clean_total": np.array([totals["clean_total"][int(i)] for i in ids], dtype=_FLOAT),
        "hour_sums": np.array([hour_sums.get(int(i), np.zeros(HOURS)) for i in ids], dtype=_FLOAT),
    }
    return stacked, sample


def _pooled_profile(
    hour_sums: NDArray[np.float64],
    totals: NDArray[np.float64],
    window: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Volume-weighted hourly shares over a group of clean days.

    Weighted by volume rather than averaging each day's ratios, because a clean day
    that happened to sell almost nothing would otherwise count as much as a busy one
    and its shape is mostly noise.
    """
    pooled = hour_sums.sum(axis=0) if hour_sums.ndim > 1 else hour_sums.copy()
    pooled = pooled * window
    total = float(totals.sum()) if np.ndim(totals) else float(totals)
    if total <= _TINY or pooled.sum() <= _TINY:
        # No clean volume to learn from: a flat shape over the window is the only
        # honest default, and shrinkage will replace it wherever a parent has data.
        flat = window.astype(_FLOAT)
        return np.asarray(flat / flat.sum(), dtype=_FLOAT)
    return np.asarray(pooled / pooled.sum(), dtype=_FLOAT)


def _fit_profiles(stacked: dict[str, NDArray[np.float64]], config: DataConfig) -> ProfileFit:
    recovery = config.recovery
    window = window_mask(config)
    k_p = recovery.profile_prior_days
    k_l = recovery.level_prior_days

    ids = stacked["series_id"].astype(np.int64)
    category = stacked["category"].astype(np.int64)
    clean_days = stacked["clean_days"]
    days = stacked["days"]
    clean_total = stacked["clean_total"]
    observed_total = stacked["observed_total"]
    hour_sums = stacked["hour_sums"]
    n = ids.size

    global_profile = _pooled_profile(hour_sums, clean_total, window)
    global_level = float(clean_total.sum() / max(clean_days.sum(), _TINY))
    global_observed_mean = float(observed_total.sum() / max(days.sum(), _TINY))

    # Series profile, shrunk to its category and the category to the whole split.
    profile = np.empty((n + 1, HOURS), dtype=_FLOAT)
    level = np.empty(n + 1, dtype=_FLOAT)
    observed_mean = np.where(days > 0, observed_total / np.maximum(days, _TINY), 0.0)

    for cat in np.unique(category):
        rows = np.flatnonzero(category == cat)
        cat_profile_raw = _pooled_profile(hour_sums[rows], clean_total[rows], window)
        cat_clean_days = float(clean_days[rows].sum())
        # A category with few clean days of its own leans on the whole split.
        weight = cat_clean_days / (cat_clean_days + k_p)
        cat_profile = weight * cat_profile_raw + (1.0 - weight) * global_profile
        cat_level = (
            float(clean_total[rows].sum() / cat_clean_days) if cat_clean_days > 0 else global_level
        )
        cat_observed_mean = float(observed_total[rows].sum() / max(days[rows].sum(), _TINY))

        own = clean_days[rows]
        own_profile = np.where(
            own[:, None] > 0,
            hour_sums[rows] * window / np.maximum(clean_total[rows, None], _TINY),
            0.0,
        )
        w = (own / (own + k_p))[:, None]
        blended = w * own_profile + (1.0 - w) * cat_profile
        profile[rows] = blended / np.maximum(blended.sum(axis=1, keepdims=True), _TINY)

        # Level prior: the category's clean-day level, rescaled by how this series
        # compares to its category on recorded sales. That carries the category's
        # clean-day information to a series with no clean day of its own without
        # also handing a corner-shop series a supermarket's volume.
        ratio = (
            observed_mean[rows] / cat_observed_mean
            if cat_observed_mean > _TINY
            else np.ones(rows.size)
        )
        prior = cat_level * ratio
        own_level = np.where(own > 0, clean_total[rows] / np.maximum(own, _TINY), 0.0)
        level[rows] = (own * own_level + k_l * prior) / (own + k_l)

    profile[n] = global_profile
    level[n] = global_level
    # Shrinkage can leave a level of zero only when a series and its category both
    # recorded nothing on a clean day. Recorded sales are the next best estimate of
    # its size; a series that never sold at all keeps zero, which is correct because
    # there is no demand there to recover.
    fallback_level = np.append(observed_mean, global_observed_mean)
    level = np.where(level > _TINY, level, np.maximum(fallback_level, 0.0))

    lookup = np.full(int(np.max(ids)) + 1 if n else 1, n, dtype=np.intp)
    lookup[ids] = np.arange(n, dtype=np.intp)

    log.info(
        "profiles fitted",
        series=n,
        series_without_clean_day=int((clean_days == 0).sum()),
        median_clean_days=float(np.median(clean_days)),
        mean_level=float(level[:n].mean()),
    )
    return ProfileFit(
        window=window,
        profile=profile,
        level=level,
        clean_days=np.append(clean_days.astype(np.int64), 0),
        lookup=lookup,
        fallback_row=n,
    )


def _censored_normal_neg_loglik(
    params: NDArray[np.float64],
    uncensored: NDArray[np.float64],
    right_at: NDArray[np.float64],
    left_zeros: int,
) -> float:
    """Type I Tobit log-likelihood with censoring on both sides.

    An in-stock hour that recorded nothing is left-censored at zero: demand was below
    the point where a sale happens, and treating that zero as an exact measurement
    would drag every overnight hour's mean negative. An out-of-stock hour is
    right-censored at whatever it did record before the shelf emptied.
    """
    mu = float(params[0])
    sigma = max(float(np.exp(params[1])), _MIN_SIGMA)
    total = 0.0
    if uncensored.size:
        z = (uncensored - mu) / sigma
        total += float((-0.5 * z * z - np.log(sigma) - 0.5 * np.log(2.0 * np.pi)).sum())
    if right_at.size:
        survival = stats.norm.sf((right_at - mu) / sigma)
        total += float(np.log(np.clip(survival, _TINY, 1.0)).sum())
    if left_zeros:
        below = stats.norm.cdf((0.0 - mu) / sigma)
        total += left_zeros * float(np.log(max(below, _TINY)))
    return -total


def _fit_cell(
    uncensored: NDArray[np.float64],
    right_at: NDArray[np.float64],
    left_zeros: int,
) -> tuple[float, float, bool]:
    positive = uncensored[uncensored > 0]
    start_mu = float(positive.mean()) if positive.size else 0.0
    start_sigma = float(positive.std(ddof=1)) if positive.size > 1 else max(start_mu, _MIN_SIGMA)
    start = np.array([start_mu, np.log(max(start_sigma, _MIN_SIGMA))], dtype=_FLOAT)
    result = optimize.minimize(
        _censored_normal_neg_loglik,
        start,
        args=(uncensored, right_at, left_zeros),
        method="L-BFGS-B",
        bounds=[(-10.0, 10.0), (np.log(_MIN_SIGMA), np.log(10.0))],
    )
    if not result.success:
        return start_mu, max(start_sigma, _MIN_SIGMA), False
    return float(result.x[0]), max(float(np.exp(result.x[1])), _MIN_SIGMA), True


def day_level(
    in_stock: NDArray[np.bool_],
    sale: NDArray[np.float64],
    profile: NDArray[np.float64],
    level: NDArray[np.float64],
    recovery: RecoveryConfig,
) -> NDArray[np.float64]:
    """The day's total demand implied by the hours that were in stock.

    Observed in-stock sales divided by the profile mass those hours hold. When too
    little of the profile survived the stockout the ratio is unstable, so the series'
    own clean-day level stands in instead.

    Both recoverers go through this, and so does the Tobit's own fit, so a day is
    always put on the same scale wherever it is read.
    """
    observed_mass = (profile * in_stock).sum(axis=1)
    observed_sales = (sale * in_stock).sum(axis=1)
    usable = observed_mass >= recovery.min_observed_profile_mass
    scaled = np.where(usable, observed_sales / np.maximum(observed_mass, _TINY), level)
    return np.asarray(np.maximum(scaled, 0.0), dtype=_FLOAT)


def _fit_tobit(
    sample: Sequence[_SampleRows],
    profiles: ProfileFit,
    stacked: dict[str, NDArray[np.float64]],
    config: DataConfig,
) -> TobitFit:
    recovery = config.recovery
    window = profiles.window
    series_to_category = dict(
        zip(
            stacked["series_id"].astype(np.int64).tolist(),
            stacked["category"].astype(np.int64).tolist(),
            strict=True,
        )
    )

    sale = np.concatenate([part.sale for part in sample])
    oos = np.concatenate([part.oos for part in sample])
    series = np.concatenate([part.series for part in sample])

    rows_of = profiles.rows_for(series)
    level = profiles.level[rows_of]
    keep = level > _TINY
    sale, oos, series = sale[keep], oos[keep], series[keep]
    profile, level = profiles.profile[rows_of[keep]], level[keep]
    censored = oos & window

    # Scale each hour by the day's own estimated total, not by the series' long-run
    # level. The parameters are applied against a day-level scale in transform, so
    # they have to be fitted against one: mixing the two makes sigma carry the
    # variation between days as well as between hours, and the conditional mean
    # inherits all of it. It also matters for the reason the project exists --
    # stockouts strike the busiest days, so a series' long-run level is the wrong
    # centre for exactly the days recovery is used on.
    day = day_level((~oos) & window, sale, profile, level, config.recovery)
    z = sale / np.maximum(day, _TINY)[:, None]
    category = np.array([series_to_category.get(int(s), -1) for s in series], dtype=np.int64)

    cats = sorted({int(c) for c in np.unique(category)})
    rows = len(cats)
    mu = np.zeros((rows + 1, HOURS), dtype=_FLOAT)
    sigma = np.full((rows + 1, HOURS), _MIN_SIGMA, dtype=_FLOAT)
    fitted = np.zeros((rows + 1, HOURS), dtype=np.bool_)
    category_row = {cat: index for index, cat in enumerate(cats)}

    def fit_group(mask: NDArray[np.bool_], row: int) -> int:
        cells = 0
        for hour in range(HOURS):
            if not window[hour]:
                continue
            values = z[mask, hour]
            is_censored = censored[mask, hour]
            observed = values[~is_censored]
            uncensored = observed[observed > 0]
            left_zeros = int((observed <= 0).sum())
            right_at = values[is_censored]
            if uncensored.size < recovery.tobit_min_uncensored:
                continue
            cell_mu, cell_sigma, ok = _fit_cell(uncensored, right_at, left_zeros)
            mu[row, hour] = cell_mu
            sigma[row, hour] = cell_sigma
            fitted[row, hour] = ok
            cells += int(ok)
        return cells

    own_cells = 0
    for cat, row in category_row.items():
        own_cells += fit_group(category == cat, row)
    # The pooled row is fitted on every category at once, for a category the
    # transform has not seen and for a category-hour too thin to fit on its own.
    pooled_cells = fit_group(np.ones(category.size, dtype=np.bool_), rows)

    thin = ~fitted[:rows]
    pooled_mu = np.broadcast_to(mu[rows], (rows, HOURS))
    pooled_sigma = np.broadcast_to(sigma[rows], (rows, HOURS))
    mu[:rows] = np.where(thin, pooled_mu, mu[:rows])
    sigma[:rows] = np.where(thin, pooled_sigma, sigma[:rows])
    usable = fitted.copy()
    usable[:rows] = np.where(thin, np.broadcast_to(fitted[rows], (rows, HOURS)), fitted[:rows])

    log.info(
        "tobit fitted",
        rows_sampled=int(z.shape[0]),
        hourly_observations=int(z.shape[0] * window.sum()),
        censored_share=float(censored[:, window].mean()),
        categories=rows,
        own_cells=own_cells,
        pooled_cells=pooled_cells,
        cells_pooled=int(thin.sum()),
        cells_without_a_fit=int((~usable[:, window]).sum()),
    )
    return TobitFit(
        mu=mu,
        sigma=sigma,
        usable=usable,
        category_row=category_row,
        fallback_row=rows,
    )


class DemandRecoverer:
    """Fit on a split's hourly sales and stock flags, then recover daily demand.

    `fit` reads chunks so a 4.5M-row split can be processed a city at a time on a
    16 GB laptop; `transform` returns one row per store-product-day with the
    recovered total beside the recorded one.
    """

    def __init__(self, method: Method = "profile", config: DataConfig | None = None) -> None:
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
        self.method: Method = method
        self.config = config or data_config()
        self.recovery: RecoveryConfig = self.config.recovery
        self.profiles: ProfileFit | None = None
        self.tobit: TobitFit | None = None

    # -- fitting ---------------------------------------------------------------

    def fit(self, source: pl.DataFrame | pl.LazyFrame | Iterable[pl.DataFrame]) -> DemandRecoverer:
        chunks = _as_chunks(source)
        rng = np.random.default_rng(settings().seed)
        stacked, sample = _accumulate(chunks, self.config, rng)
        self.profiles = _fit_profiles(stacked, self.config)
        if self.method == "tobit":
            self.tobit = _fit_tobit(sample, self.profiles, stacked, self.config)
        return self

    # -- transforming ----------------------------------------------------------

    def transform(self, frame: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
        if self.profiles is None:
            raise RuntimeError("call fit before transform")
        table = frame.collect() if isinstance(frame, pl.LazyFrame) else frame
        if table.is_empty():
            return _empty_result(table, self.config)

        profiles = self.profiles
        window = profiles.window
        sale, oos = _arrays(table)
        series = as_int_array(table["series_id"])
        rows = profiles.rows_for(series)
        profile = profiles.profile[rows]
        level = profiles.level[rows]

        censored = oos & window
        in_stock = (~oos) & window
        recorded = (sale * window).sum(axis=1)

        if self.method == "profile":
            hourly = self._profile_hourly(sale, profile, level, censored, in_stock)
        else:
            hourly = self._tobit_hourly(table, sale, profile, level, censored, in_stock)

        recovered_raw = (hourly * window).sum(axis=1)
        recovered, capped = self._bound(recovered_raw, recorded, level)
        return _result_frame(table, self.config, recorded, recovered, censored, capped)

    def _profile_hourly(
        self,
        sale: NDArray[np.float64],
        profile: NDArray[np.float64],
        level: NDArray[np.float64],
        censored: NDArray[np.bool_],
        in_stock: NDArray[np.bool_],
    ) -> NDArray[np.float64]:
        day = day_level(in_stock, sale, profile, level, self.recovery)
        expected = profile * day[:, None]
        # 2.92% of out-of-stock hours still record a sale, so the shelf emptied part
        # way through: what was recorded is a floor on that hour's demand.
        return np.where(censored, np.maximum(expected, sale), sale)

    def _tobit_hourly(
        self,
        table: pl.DataFrame,
        sale: NDArray[np.float64],
        profile: NDArray[np.float64],
        level: NDArray[np.float64],
        censored: NDArray[np.bool_],
        in_stock: NDArray[np.bool_],
    ) -> NDArray[np.float64]:
        if self.tobit is None:
            raise RuntimeError("the tobit method was not fitted")
        tobit = self.tobit
        category = as_int_array(table["first_category_id"])
        rows = tobit.rows_for(category)
        # Parameters are fitted on demand divided by the series level, so they scale
        # back by that same level. The day's own in-stock hours set the level here,
        # which lets a busy day be recovered as a busy day rather than an average one.
        day = day_level(in_stock, sale, profile, level, self.recovery)
        scale = np.maximum(day, _TINY)[:, None]
        mu = tobit.mu[rows] * scale
        sigma = np.maximum(tobit.sigma[rows] * scale, _MIN_SIGMA)

        standardized = (sale - mu) / sigma
        survival = np.clip(stats.norm.sf(standardized), _TINY, 1.0)
        # Expected demand given it was at least what the hour recorded: the inverse
        # Mills ratio is the whole point of the censored fit.
        conditional = mu + sigma * (stats.norm.pdf(standardized) / survival)
        # Hours with no fit of their own fall back to the profile estimate rather
        # than to parameters nothing supports.
        estimate = np.where(tobit.usable[rows], conditional, profile * day[:, None])
        return np.where(censored, np.maximum(estimate, sale), sale)

    def _bound(
        self,
        recovered: NDArray[np.float64],
        recorded: NDArray[np.float64],
        level: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Floor recovered demand at what was recorded, and cap the uplift.

        Without the cap a day that sold a single unit in its only in-stock hour can
        be scaled into the hundreds. The ceiling is a multiple of the recorded total,
        or of the series' clean-day level on a day that recorded nothing at all.
        """
        ceiling = self.recovery.max_uplift * np.where(recorded > 0, recorded, level)
        floored = np.maximum(recovered, recorded)
        capped = floored > ceiling
        return np.where(capped, ceiling, floored), capped


def _as_chunks(
    source: pl.DataFrame | pl.LazyFrame | Iterable[pl.DataFrame],
) -> Iterator[pl.DataFrame]:
    if isinstance(source, pl.LazyFrame):
        yield source.collect()
    elif isinstance(source, pl.DataFrame):
        yield source
    else:
        yield from source


def _passthrough(table: pl.DataFrame, config: DataConfig) -> list[str]:
    wanted = ["row", "series_id", *config.series_key, "city_id", "first_category_id", "date"]
    return [name for name in wanted if name in table.columns]


RESULT_COLUMNS: dict[str, pl.DataType] = {
    "sale_recorded": pl.Float64(),
    "demand_recovered": pl.Float64(),
    "uplift": pl.Float64(),
    "oos_hours_window": pl.Int32(),
    "is_censored": pl.Boolean(),
    "is_capped": pl.Boolean(),
}


def _empty_result(table: pl.DataFrame, config: DataConfig) -> pl.DataFrame:
    """The result schema with no rows, so a city with nothing in it still concatenates."""
    kept = {name: table.schema[name] for name in _passthrough(table, config)}
    return pl.DataFrame(schema={**kept, **RESULT_COLUMNS})


def _result_frame(
    table: pl.DataFrame,
    config: DataConfig,
    recorded: NDArray[np.float64],
    recovered: NDArray[np.float64],
    censored: NDArray[np.bool_],
    capped: NDArray[np.bool_],
) -> pl.DataFrame:
    oos_hours = censored.sum(axis=1).astype(np.int32)
    return table.select(_passthrough(table, config)).with_columns(
        pl.Series("sale_recorded", recorded),
        pl.Series("demand_recovered", recovered),
        pl.Series("uplift", recovered - recorded),
        pl.Series("oos_hours_window", oos_hours),
        pl.Series("is_censored", oos_hours > 0),
        pl.Series("is_capped", capped),
    )
