"""Syntetos-Boylan classification, checked against series built to land in each
quadrant rather than against whatever the real data happens to produce."""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from fresh.classify import MIN_NONZERO_DAYS, classify, write
from fresh.config import DataConfig


def _series(values: list[float], series_id: int = 0) -> list[dict]:
    start = date(2024, 4, 1)
    return [
        {
            "store_id": series_id,
            "product_id": 0,
            "series_id": series_id,
            "first_category_id": 0,
            "city_id": 0,
            "date": start + timedelta(days=i),
            "sale_amount": v,
        }
        for i, v in enumerate(values)
    ]


def _classify(values: list[float], config: DataConfig) -> dict:
    frame = pl.DataFrame(_series(values)).lazy()
    return classify(frame, "sale_amount", config).row(0, named=True)


def test_steady_daily_demand_is_smooth(fixture_config: DataConfig) -> None:
    row = _classify([10.0, 10.5, 9.5, 10.2, 9.8, 10.1, 9.9, 10.3], fixture_config)
    assert row["demand_class"] == "smooth"
    assert row["adi"] == pytest.approx(1.0)
    assert row["cv2"] < fixture_config.demand_classes.cv2_cut


def test_daily_but_wildly_varying_demand_is_erratic(fixture_config: DataConfig) -> None:
    row = _classify([1.0, 20.0, 2.0, 30.0, 1.5, 25.0, 3.0, 18.0], fixture_config)
    assert row["demand_class"] == "erratic"
    assert row["adi"] == pytest.approx(1.0)
    assert row["cv2"] > fixture_config.demand_classes.cv2_cut


def test_occasional_but_steady_demand_is_intermittent(fixture_config: DataConfig) -> None:
    values = [10.0, 0.0, 0.0, 10.2, 0.0, 0.0, 9.8, 0.0, 0.0, 10.1, 0.0, 0.0]
    row = _classify(values, fixture_config)
    assert row["demand_class"] == "intermittent"
    assert row["adi"] == pytest.approx(3.0)


def test_occasional_and_wildly_varying_demand_is_lumpy(fixture_config: DataConfig) -> None:
    values = [1.0, 0.0, 0.0, 40.0, 0.0, 0.0, 2.0, 0.0, 0.0, 35.0, 0.0, 0.0]
    row = _classify(values, fixture_config)
    assert row["demand_class"] == "lumpy"
    assert row["adi"] >= fixture_config.demand_classes.adi_cut
    assert row["cv2"] >= fixture_config.demand_classes.cv2_cut


def test_a_series_with_almost_no_demand_is_not_classified(fixture_config: DataConfig) -> None:
    """Two demand days give a coefficient of variation built on two points. Calling
    that lumpy would be inventing a class for a series nobody can forecast."""
    values = [0.0] * 10
    values[2] = 5.0
    values[7] = 5.0
    row = _classify(values, fixture_config)
    assert row["nonzero_days"] < MIN_NONZERO_DAYS
    assert row["demand_class"] == "too_sparse"


def test_a_series_that_never_sells_is_not_classified(fixture_config: DataConfig) -> None:
    row = _classify([0.0] * 10, fixture_config)
    assert row["demand_class"] == "too_sparse"
    assert row["adi"] is None


def test_cut_points_come_from_config_not_from_the_code(fixture_config: DataConfig) -> None:
    values = [1.0, 20.0, 2.0, 30.0, 1.5, 25.0, 3.0, 18.0]
    assert _classify(values, fixture_config)["demand_class"] == "erratic"

    relaxed = fixture_config.model_copy(deep=True)
    relaxed.demand_classes.cv2_cut = 99.0
    assert _classify(values, relaxed)["demand_class"] == "smooth"


def test_every_series_gets_exactly_one_row(fixture_config: DataConfig) -> None:
    from fresh.prepare import build_all, scan

    build_all(fixture_config)
    table = classify(scan("train", fixture_config), "sale_amount", fixture_config)
    assert table.height == 6
    assert table["series_id"].n_unique() == 6
    assert set(table["demand_class"].unique()) <= {
        "smooth",
        "erratic",
        "intermittent",
        "lumpy",
        "too_sparse",
    }


def test_written_summary_shares_add_to_one(fixture_config: DataConfig) -> None:
    from fresh.prepare import build_all, scan

    build_all(fixture_config)
    table = classify(scan("train", fixture_config), "sale_amount", fixture_config)
    write(table, "test", fixture_config)
    summary = pl.read_csv(
        fixture_config.paths.reports / "tables" / "demand_classes_test_summary.csv"
    )
    assert summary["series_share"].sum() == pytest.approx(1.0)
    assert summary["volume_share"].sum() == pytest.approx(1.0)
