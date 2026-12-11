"""The forecasters, from the one a store manager already uses to the global model.

Everything here predicts the same thing in the same shape: one row per series, day
and horizon, with a column per quantile. That is what makes the comparison fair and
what lets the reorder engine in Phase 4 read any of them without caring which won.

The baselines are not a formality. "Same weekday last week" is what a lot of small
grocers actually do, and a model that cannot beat it is not worth deploying. Their
quantiles come from the spread of each series' own recent history, so they are
genuine probabilistic forecasts rather than a point forecast with a fake interval
bolted on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fresh import logs
from fresh.config import DataConfig, settings
from fresh.metrics import QUANTILES, quantile_column

if TYPE_CHECKING:
    import lightgbm as lgb

log = logs.get("forecast")

# Spread of a series' own residuals around its recent mean, used to turn a baseline
# point forecast into quantiles. Estimated on the same history the point came from.
BASELINE_SPREAD_WINDOW = 28


def _quantile_frame(
    index: pl.DataFrame,
    values: dict[float, NDArray[np.float64]],
    quantiles: tuple[float, ...],
) -> pl.DataFrame:
    """Attach quantile columns to an index frame, sorted so they never cross."""
    stacked = np.column_stack([values[q] for q in quantiles])
    # Quantile models are fitted independently and can cross on an awkward row.
    # Sorting each row is the standard repair and cannot make calibration worse.
    stacked = np.sort(stacked, axis=1)
    stacked = np.maximum(stacked, 0.0)
    return index.with_columns(
        [pl.Series(quantile_column(q), stacked[:, i]) for i, q in enumerate(quantiles)]
    )


def _index(frame: pl.DataFrame) -> pl.DataFrame:
    keep = [
        "series_id",
        "origin",
        "date",
        "horizon",
        "y_true",
        # Both targets travel with every prediction, so a model trained on recorded
        # sales can still be scored against recovered demand. That is the ablation.
        "demand_recovered",
        "sale_recorded",
        "oos_hours_window",
        "is_censored",
        "demand_class",
        "first_category_id",
        "split",
    ]
    return frame.select([c for c in keep if c in frame.columns])


# -- baselines ----------------------------------------------------------------


def seasonal_naive(frame: pl.DataFrame, quantiles: tuple[float, ...] = QUANTILES) -> pl.DataFrame:
    """Same weekday last week, with quantiles from the series' own weekly spread.

    The day being forecast is `origin + h`, so the same weekday a week earlier is
    `origin + h - 7`, which is `8 - h` lags back. Horizons 1 to 7 therefore read
    lag_7 down to lag_1, and every one of those columns is in the feature table.
    """
    point = pl.col("lag_7")
    for horizon in range(1, 8):
        point = (
            pl.when(pl.col("horizon") == horizon)
            .then(pl.col(f"lag_{8 - horizon}"))
            .otherwise(point)
        )
    prepared = frame.with_columns(
        point.fill_null(pl.col("roll_mean_7")).fill_null(0.0).alias("_point"),
        pl.col("roll_std_7").fill_null(0.0).alias("_spread"),
    )
    return _from_point_and_spread(prepared, quantiles)


def moving_average(frame: pl.DataFrame, quantiles: tuple[float, ...] = QUANTILES) -> pl.DataFrame:
    """The mean of the last seven days, with quantiles from their spread."""
    prepared = frame.with_columns(
        pl.col("roll_mean_7").fill_null(0.0).alias("_point"),
        pl.col("roll_std_7").fill_null(0.0).alias("_spread"),
    )
    return _from_point_and_spread(prepared, quantiles)


def _from_point_and_spread(frame: pl.DataFrame, quantiles: tuple[float, ...]) -> pl.DataFrame:
    """Normal quantiles around a point forecast, floored at zero.

    A normal is the wrong shape for demand that is skewed and bounded below, which is
    exactly why the baselines are baselines. It is stated here rather than hidden so
    the pinball numbers can be read for what they are.
    """
    point = np.asarray(frame["_point"].to_numpy(), dtype=np.float64)
    spread = np.maximum(np.asarray(frame["_spread"].to_numpy(), dtype=np.float64), 1e-9)
    return _quantile_frame(_index(frame), _normal_quantiles(point, spread, quantiles), quantiles)


def _normal_quantiles(
    point: NDArray[np.float64],
    spread: NDArray[np.float64],
    quantiles: tuple[float, ...],
) -> dict[float, NDArray[np.float64]]:
    from scipy import stats

    return {q: point + spread * float(stats.norm.ppf(q)) for q in quantiles}


# -- intermittent-demand methods ----------------------------------------------


def _croston_tsb(
    history: NDArray[np.float64],
    alpha: float = 0.1,
    beta: float = 0.1,
) -> float:
    """Teunter-Syntetos-Babai: smooth the demand size and the demand probability.

    TSB rather than plain Croston because Croston's estimate does not decay when a
    series stops selling, which is the failure mode that matters for perishables
    being delisted.
    """
    probability = float((history > 0).mean()) if history.size else 0.0
    sizes = history[history > 0]
    size = float(sizes.mean()) if sizes.size else 0.0
    for value in history:
        if value > 0:
            probability += alpha * (1.0 - probability)
            size += beta * (value - size)
        else:
            probability += alpha * (0.0 - probability)
    return probability * size


def tsb(
    frame: pl.DataFrame,
    panel: pl.DataFrame,
    target: str,
    quantiles: tuple[float, ...] = QUANTILES,
) -> pl.DataFrame:
    """TSB on each series in `frame`, using its history up to each origin.

    Phase 2 left 136 series classed intermittent or lumpy on recovered demand, down
    from 1,564 on raw sales, so this runs on a small corner of the catalogue by
    design. It is built because the comparison is only honest if the specialist
    method is actually in it.
    """
    points, spreads = [], []
    panel_sorted = panel.sort("series_id", "date")
    grouped: dict[int, pl.DataFrame] = {
        int(key[0]): part for key, part in panel_sorted.group_by("series_id", maintain_order=True)
    }
    for row in frame.select("series_id", "origin").iter_rows(named=True):
        history_frame = grouped.get(int(row["series_id"]))
        if history_frame is None:
            points.append(0.0)
            spreads.append(0.0)
            continue
        history = np.asarray(
            history_frame.filter(pl.col("date") <= row["origin"])[target].to_numpy(),
            dtype=np.float64,
        )
        points.append(_croston_tsb(history))
        spreads.append(float(history.std(ddof=1)) if history.size > 1 else 0.0)

    point = np.asarray(points, dtype=np.float64)
    spread = np.maximum(np.asarray(spreads, dtype=np.float64), 1e-9)
    values = _normal_quantiles(point, spread, quantiles)
    log.info("tsb forecast", rows=frame.height, series=frame["series_id"].n_unique())
    return _quantile_frame(_index(frame), values, quantiles)


def ets(
    frame: pl.DataFrame,
    panel: pl.DataFrame,
    target: str,
    quantiles: tuple[float, ...] = QUANTILES,
) -> pl.DataFrame:
    """AutoETS per series on a sample, through statsforecast.

    Fitted one series at a time, which is why it runs on a sample rather than on all
    50,000. The quantiles come from the model's own residual spread.
    """
    from statsforecast.models import AutoETS

    panel_sorted = panel.sort("series_id", "date")
    grouped: dict[int, pl.DataFrame] = {
        int(key[0]): part for key, part in panel_sorted.group_by("series_id", maintain_order=True)
    }
    cache: dict[tuple[int, object], tuple[NDArray[np.float64], float]] = {}
    points, spreads = [], []
    for row in frame.select("series_id", "origin", "horizon").iter_rows(named=True):
        key = (int(row["series_id"]), row["origin"])
        if key not in cache:
            history_frame = grouped.get(key[0])
            history = (
                np.zeros(0, dtype=np.float64)
                if history_frame is None
                else np.asarray(
                    history_frame.filter(pl.col("date") <= row["origin"])[target].to_numpy(),
                    dtype=np.float64,
                )
            )
            if history.size < 2 * 7:
                cache[key] = (
                    np.full(7, float(history.mean()) if history.size else 0.0),
                    0.0,
                )
            else:
                try:
                    fitted = AutoETS(season_length=7).forecast(y=history, h=7)
                    cache[key] = (
                        np.asarray(fitted["mean"], dtype=np.float64),
                        float(np.std(history, ddof=1)),
                    )
                except Exception:  # noqa: BLE001 - a failed fit falls back, it does not stop the run
                    cache[key] = (
                        np.full(7, float(history.mean())),
                        float(np.std(history, ddof=1)),
                    )
        forecast, series_spread = cache[key]
        points.append(float(forecast[min(int(row["horizon"]), len(forecast)) - 1]))
        spreads.append(series_spread)

    point = np.asarray(points, dtype=np.float64)
    spread = np.maximum(np.asarray(spreads, dtype=np.float64), 1e-9)
    values = _normal_quantiles(point, spread, quantiles)
    log.info("ets forecast", rows=frame.height, series=frame["series_id"].n_unique())
    return _quantile_frame(_index(frame), values, quantiles)


# -- the global quantile model ------------------------------------------------


@dataclass
class GbmConfig:
    """LightGBM settings. Deliberately modest: this runs on a 16 GB laptop."""

    num_leaves: int = 63
    learning_rate: float = 0.08
    n_estimators: int = 400
    min_child_samples: int = 50
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.8
    max_bin: int = 127
    n_jobs: int = -1


@dataclass
class QuantileGbm:
    """One LightGBM per quantile, sharing a feature set.

    A single global model across all 50,000 series rather than one model per series:
    with 90 days of history a per-series model has nothing to learn from, while a
    global one borrows the weekly shape and the promotion response from every other
    series in the category.
    """

    quantiles: tuple[float, ...] = QUANTILES
    params: GbmConfig = field(default_factory=GbmConfig)
    config: DataConfig | None = None
    models: dict[float, lgb.LGBMRegressor] = field(default_factory=dict)
    features: list[str] = field(default_factory=list)

    def fit(self, train: pl.DataFrame, features: list[str]) -> QuantileGbm:
        import lightgbm as lgb

        self.features = features
        x = train.select(features).to_numpy()
        y = train["y_true"].to_numpy()
        for quantile in self.quantiles:
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=quantile,
                random_state=settings().seed,
                verbosity=-1,
                **vars(self.params),
            )
            model.fit(x, y)
            self.models[quantile] = model
        log.info(
            "gbm fitted",
            quantiles=list(self.quantiles),
            rows=train.height,
            features=len(features),
            trees=self.params.n_estimators,
        )
        return self

    def predict(self, frame: pl.DataFrame) -> pl.DataFrame:
        if not self.models:
            raise RuntimeError("call fit before predict")
        x = frame.select(self.features).to_numpy()
        values: dict[float, NDArray[np.float64]] = {
            q: np.asarray(model.predict(x), dtype=np.float64) for q, model in self.models.items()
        }
        return _quantile_frame(_index(frame), values, self.quantiles)

    def importance(self) -> pl.DataFrame:
        """Gain importance of the median model, which is the one read as a point."""
        from fresh.metrics import POINT_QUANTILE

        model = self.models[POINT_QUANTILE]
        gains = model.booster_.feature_importance(importance_type="gain")
        # The booster is fitted on a bare array, so the names come from the fit call
        # rather than from the model; they are in the same order by construction.
        return (
            pl.DataFrame({"feature": self.features, "gain": gains})
            .with_columns((pl.col("gain") / pl.col("gain").sum()).alias("share"))
            .sort("gain", descending=True)
        )


# -- conformal calibration ----------------------------------------------------


@dataclass
class Conformal:
    """Shift each quantile by what a held-out window says it was missing by.

    A quantile model fitted by pinball loss is not calibrated: its 90th percentile
    might hold 84% of outcomes. For each quantile the residual `y - prediction` is
    collected on a window the model never trained on, and its own empirical quantile
    is added back. One offset per quantile and horizon, because a forecast seven days
    out is wronger than one made for tomorrow and a single offset would split the
    difference and calibrate neither.
    """

    quantiles: tuple[float, ...] = QUANTILES
    offsets: dict[tuple[float, int], float] = field(default_factory=dict)

    def fit(self, calibration: pl.DataFrame) -> Conformal:
        for quantile in self.quantiles:
            column = quantile_column(quantile)
            residual = calibration.select(
                "horizon", (pl.col("y_true") - pl.col(column)).alias("residual")
            )
            for horizon, part in residual.group_by("horizon"):
                key = (quantile, int(horizon[0]))
                self.offsets[key] = float(part["residual"].quantile(quantile) or 0.0)
        log.info(
            "conformal calibrated",
            rows=calibration.height,
            offsets=len(self.offsets),
            median_shift=float(np.median([abs(v) for v in self.offsets.values()])),
        )
        return self

    def apply(self, predictions: pl.DataFrame) -> pl.DataFrame:
        adjusted = predictions
        for quantile in self.quantiles:
            column = quantile_column(quantile)
            mapping = {h: v for (q, h), v in self.offsets.items() if q == quantile}
            if not mapping:
                continue
            shift = pl.col("horizon").replace_strict(mapping, default=0.0, return_dtype=pl.Float64)
            adjusted = adjusted.with_columns((pl.col(column) + shift).alias(column))
        columns = [quantile_column(q) for q in self.quantiles]
        values = np.sort(adjusted.select(columns).to_numpy(), axis=1)
        values = np.maximum(values, 0.0)
        return adjusted.with_columns(
            [pl.Series(name, values[:, i]) for i, name in enumerate(columns)]
        )
