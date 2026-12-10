"""Tests for demand recovery.

The properties worth holding are the ones a wrong recoverer would break quietly: a
fully stocked day must come back untouched, recovered demand must never fall below
what the till recorded, and a series with no clean day of its own must still get a
usable answer from its category. Those are checked as invariants rather than against
fixed numbers, so the tests survive a change of shrinkage weight.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from fresh import masking
from fresh.config import DataConfig
from fresh.prepare import build_all, scan
from fresh.recover import BASELINE_LABEL, METHODS, DemandRecoverer
from tests.conftest import BASE_PROFILE

# The fixture's hourly shares sum to just under 1, so a "total" of 4.0 spread over it
# sells this much. Stated once rather than hidden inside each expected number.
PROFILE_MASS = sum(BASE_PROFILE)


def _rows(
    specs: list[tuple[int, int, float, tuple[int, ...]]],
) -> pl.DataFrame:
    """Build the four columns a recoverer reads, from (series, category, total, oos)."""
    sale, status, series, category = [], [], [], []
    for series_id, category_id, total, oos in specs:
        hours = [0.0 if hour in oos else total * BASE_PROFILE[hour] for hour in range(24)]
        sale.append(hours)
        status.append([1 if hour in oos else 0 for hour in range(24)])
        series.append(series_id)
        category.append(category_id)
    return pl.DataFrame(
        {
            "series_id": series,
            "first_category_id": category,
            "hours_sale": sale,
            "hours_stock_status": status,
        }
    )


def _sampled_rows(frame: pl.LazyFrame, classes: pl.DataFrame) -> pl.DataFrame:
    return (
        frame.filter(pl.col("series_id").is_in(classes["series_id"]))
        .select("series_id", "first_category_id", "hours_sale", "hours_stock_status")
        .collect()
    )


def _clean_and_censored(series_id: int, category: int, total: float, oos: tuple[int, ...]):
    """Ten clean days to learn a shape from, then one censored day to recover."""
    return [(series_id, category, total, ()) for _ in range(10)] + [
        (series_id, category, total, oos)
    ]


@pytest.mark.parametrize("method", METHODS)
def test_clean_days_are_returned_untouched(method: str, fixture_config: DataConfig) -> None:
    build_all(fixture_config)
    frame = scan("train", fixture_config)
    out = DemandRecoverer(method=method, config=fixture_config).fit(frame).transform(frame)

    clean = out.filter(~pl.col("is_censored"))
    assert clean.height > 0
    assert (clean["demand_recovered"] - clean["sale_recorded"]).abs().max() == 0.0


@pytest.mark.parametrize("method", METHODS)
def test_recovered_demand_never_falls_below_recorded(
    method: str, fixture_config: DataConfig
) -> None:
    build_all(fixture_config)
    frame = scan("train", fixture_config)
    out = DemandRecoverer(method=method, config=fixture_config).fit(frame).transform(frame)

    assert (out["demand_recovered"] >= out["sale_recorded"] - 1e-9).all()
    assert out.filter(pl.col("is_censored"))["uplift"].sum() > 0


@pytest.mark.parametrize("method", METHODS)
def test_a_known_total_is_recovered_from_its_surviving_hours(
    method: str, fixture_config: DataConfig
) -> None:
    """Every day of this series sells 4.0 on the same shape, so truth is known.

    The censored day loses 16:00 to 21:00, which holds 30.9% of the fixture's hourly
    shares. A recoverer that scales by the surviving mass gets the full day back.
    """
    truth = 4.0 * PROFILE_MASS
    frame = _rows(_clean_and_censored(0, 0, 4.0, tuple(range(16, 22))))
    out = DemandRecoverer(method=method, config=fixture_config).fit(frame).transform(frame)

    censored = out.filter(pl.col("is_censored"))
    assert censored.height == 1
    assert censored["sale_recorded"][0] == pytest.approx(truth - 4.0 * sum(BASE_PROFILE[16:22]))
    assert censored["demand_recovered"][0] == pytest.approx(truth, rel=0.02)


@pytest.mark.parametrize("method", METHODS)
def test_hours_outside_the_trading_window_are_recovered_too(
    method: str, fixture_config: DataConfig
) -> None:
    """A stockout at 23:00 is invisible to stock_hour6_22_cnt but not to recovery.

    4.81% of daily sales fall outside 06:00-21:00, so a recoverer that only read the
    annotated window would call this day clean and leave the demand censored.
    """
    assert fixture_config.recover_hours == (0, 24)
    frame = _rows(_clean_and_censored(0, 0, 4.0, (22, 23)))
    out = DemandRecoverer(method=method, config=fixture_config).fit(frame).transform(frame)

    censored = out.filter(pl.col("is_censored"))
    assert censored.height == 1
    assert censored["oos_hours_window"][0] == 2
    assert censored["uplift"][0] > 0


@pytest.mark.parametrize("method", METHODS)
def test_a_series_with_no_clean_day_borrows_its_category(
    method: str, fixture_config: DataConfig
) -> None:
    """88 real series never have a fully in-stock day. They still need an answer."""
    specs = [spec for sid in (0, 1, 2) for spec in _clean_and_censored(sid, 7, 4.0, (18, 19, 20))]
    # Series 9 is in the same category and is never once fully in stock.
    specs += [(9, 7, 4.0, tuple(range(17, 24))) for _ in range(11)]
    out = (
        DemandRecoverer(method=method, config=fixture_config)
        .fit(_rows(specs))
        .transform(_rows(specs))
    )

    thin = out.filter(pl.col("series_id") == 9)
    assert thin.height == 11
    assert (thin["is_censored"]).all()
    assert thin["demand_recovered"].min() > thin["sale_recorded"].min()


def test_the_uplift_cap_is_enforced_and_flagged(fixture_config: DataConfig) -> None:
    """A day that recorded almost nothing must not be scaled without limit."""
    capped_config = fixture_config.model_copy(
        update={"recovery": fixture_config.recovery.model_copy(update={"max_uplift": 1.5})}
    )
    # In stock for one quiet hour only, so the surviving profile mass is tiny.
    specs = _clean_and_censored(0, 0, 4.0, tuple(h for h in range(24) if h != 3))
    out = (
        DemandRecoverer(method="profile", config=capped_config)
        .fit(_rows(specs))
        .transform(_rows(specs))
    )

    censored = out.filter(pl.col("is_censored"))
    assert censored["is_capped"][0]
    assert censored["demand_recovered"][0] == pytest.approx(1.5 * censored["sale_recorded"][0])


def test_transform_before_fit_is_an_error(fixture_config: DataConfig) -> None:
    frame = _rows([(0, 0, 4.0, ())])
    with pytest.raises(RuntimeError, match="call fit before transform"):
        DemandRecoverer(config=fixture_config).transform(frame)


def test_an_unknown_method_is_rejected(fixture_config: DataConfig) -> None:
    with pytest.raises(ValueError, match="unknown method"):
        DemandRecoverer(method="magic", config=fixture_config)  # type: ignore[arg-type]


def test_the_profile_sums_to_one_over_the_recovery_window(fixture_config: DataConfig) -> None:
    specs = [spec for sid in (0, 1) for spec in _clean_and_censored(sid, 0, 4.0, (18, 19))]
    fitted = DemandRecoverer(config=fixture_config).fit(_rows(specs))
    assert fitted.profiles is not None
    assert np.allclose(fitted.profiles.profile.sum(axis=1), 1.0)


def test_masking_hides_days_that_were_in_stock(fixture_config: DataConfig) -> None:
    build_all(fixture_config)
    frame = scan("train", fixture_config)
    classes = masking.sample_series(frame, fixture_config)
    rows = _sampled_rows(frame, classes)
    masked = masking.build_masked(rows, classes, fixture_config)

    assert masked.truth.height > 0
    assert (masked.truth["masked_hours"] > 0).all()
    assert (masked.truth["true_total"] > 0).all()
    # Every test day was fully in stock before masking and is censored after it.
    original = rows.with_row_index("row").join(masked.truth.select("row"), on="row", how="inner")
    assert original["hours_stock_status"].list.sum().sum() == 0
    after = masked.frame.join(masked.truth.select("row"), on="row", how="inner")
    assert (after["hours_stock_status"].list.sum() > 0).all()


def test_masking_test_scores_every_method_and_the_baseline(fixture_config: DataConfig) -> None:
    build_all(fixture_config)
    scores, by_hours = masking.run("train", fixture_config)

    assert set(scores["method"]) == {BASELINE_LABEL, *METHODS}
    assert "all" in set(scores["demand_class"])
    assert not by_hours.is_empty()

    overall = scores.filter(pl.col("demand_class") == "all")
    baseline = float(overall.filter(pl.col("method") == BASELINE_LABEL)["wape"][0])
    assert baseline > 0
    for method in METHODS:
        assert float(overall.filter(pl.col("method") == method)["wape"][0]) < baseline
    assert masking.choose(scores) in METHODS


def test_the_masking_test_does_not_fit_on_the_days_it_scores(fixture_config: DataConfig) -> None:
    """The masked days must look censored to the fit, or the profile sees the answer."""
    build_all(fixture_config)
    frame = scan("train", fixture_config)
    classes = masking.sample_series(frame, fixture_config)
    rows = _sampled_rows(frame, classes)
    masked = masking.build_masked(rows, classes, fixture_config)

    recoverer = DemandRecoverer(config=fixture_config).fit(masked.frame)
    assert recoverer.profiles is not None
    clean_after = masked.frame.with_columns(
        pl.col("hours_stock_status").list.sum().alias("oos")
    ).filter(pl.col("oos") == 0)
    # No test day is left among the clean days the profile is learned from.
    assert clean_after.join(masked.truth.select("row"), on="row", how="inner").is_empty()
