from __future__ import annotations

import pytest
from pydantic import ValidationError

from fresh.config import CostConfig, DataConfig, SupplyConfig, data_config, supply_config


def test_shipped_configs_load() -> None:
    assert data_config().source.hf_repo == "Dingdong-Inc/FreshRetailNet-50K"
    assert supply_config().defaults.profile in supply_config().perishability_profiles


def test_trading_window_is_sixteen_hours() -> None:
    """The column is named stock_hour6_22_cnt but counts hours 6 to 21 inclusive.
    Verified against all 4.5M training rows; the config must not drift back to 17."""
    config = data_config()
    assert config.trading_hours_count == 16
    assert list(config.trading_hour_range) == list(range(6, 22))


def test_critical_ratio_rises_as_expiry_risk_falls() -> None:
    costs = CostConfig(understock=1.0, overstock=0.05, waste=0.35)
    assert costs.critical_ratio(1.0) == pytest.approx(1 / 1.40)
    assert costs.critical_ratio(0.0) == pytest.approx(1 / 1.05)
    assert costs.critical_ratio(0.0) > costs.critical_ratio(1.0)


def test_critical_ratio_rejects_impossible_risk() -> None:
    with pytest.raises(ValueError, match="expiry_risk"):
        CostConfig(understock=1.0, overstock=0.05, waste=0.35).critical_ratio(1.5)


def test_stock_status_polarity_cannot_be_flipped_in_config() -> None:
    base = data_config().model_dump()
    base["stock_status_one_means"] = "in_stock"
    with pytest.raises(ValidationError, match="out of stock"):
        DataConfig(**base)


@pytest.mark.parametrize("window", [(22, 6), (6, 25), (6, 6)])
def test_bad_hour_windows_are_rejected(window: tuple[int, int]) -> None:
    base = data_config().model_dump()
    base["trading_hours"] = window
    with pytest.raises(ValidationError):
        DataConfig(**base)


def test_unknown_profile_is_rejected() -> None:
    base = supply_config().model_dump()
    base["category_profiles"] = {1: "does_not_exist"}
    with pytest.raises(ValidationError, match="unknown profiles"):
        SupplyConfig(**base)
