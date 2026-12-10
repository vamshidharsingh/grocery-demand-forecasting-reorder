"""Typed configuration loaded from YAML. No magic numbers anywhere else."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"


class SourceConfig(BaseModel):
    hf_repo: str
    revision: str = "main"
    license: str
    citation: str
    files: dict[str, str]


class PathsConfig(BaseModel):
    raw: Path
    parquet: Path
    reports: Path

    def resolved(self, root: Path = REPO_ROOT) -> PathsConfig:
        return PathsConfig(
            raw=root / self.raw,
            parquet=root / self.parquet,
            reports=root / self.reports,
        )


class DemandClassConfig(BaseModel):
    """Syntetos-Boylan cut points on average demand interval and squared CV."""

    adi_cut: float = 1.32
    cv2_cut: float = 0.49


class DataConfig(BaseModel):
    source: SourceConfig
    checksums: dict[str, str] = Field(default_factory=dict)
    paths: PathsConfig
    series_key: list[str]
    # Both windows are half-open [start, end), in local hours.
    trading_hours: tuple[int, int]
    recover_hours: tuple[int, int] = (0, 24)
    stock_status_one_means: str = "out_of_stock"
    discount_missing_sentinel: float = 0.0
    demand_classes: DemandClassConfig = Field(default_factory=DemandClassConfig)

    @model_validator(mode="after")
    def _check_hours(self) -> DataConfig:
        for name in ("trading_hours", "recover_hours"):
            start, end = getattr(self, name)
            if not 0 <= start < end <= 24:
                raise ValueError(
                    f"{name} must satisfy 0 <= start < end <= 24, got [{start}, {end})"
                )
        if self.stock_status_one_means != "out_of_stock":
            raise ValueError(
                "hours_stock_status was verified as 1 = out of stock on 100% of train rows; "
                f"got stock_status_one_means={self.stock_status_one_means!r}"
            )
        return self

    @property
    def trading_hour_range(self) -> range:
        return range(*self.trading_hours)

    @property
    def trading_hours_count(self) -> int:
        start, end = self.trading_hours
        return end - start

    @property
    def recover_hour_range(self) -> range:
        return range(*self.recover_hours)


class PerishabilityProfile(BaseModel):
    shelf_life_days: int = Field(gt=0)
    lead_time_days: int = Field(ge=0)


class SupplyDefaults(BaseModel):
    profile: str
    case_pack: float = Field(gt=0)
    min_order_qty: float = Field(ge=0)
    max_order_demand_multiple: float = Field(gt=0)
    review_period_days: int = Field(gt=0)


class CostConfig(BaseModel):
    """Relative costs. Sales are normalized by an undisclosed coefficient, so only
    the ratios between these are meaningful, never their absolute size."""

    understock: float = Field(gt=0)
    overstock: float = Field(ge=0)
    waste: float = Field(ge=0)

    def critical_ratio(self, expiry_risk: float = 1.0) -> float:
        """Newsvendor critical ratio Cu / (Cu + Co), the quantile to order up to.

        Overage cost blends holding and waste: a surplus unit is held at least one
        night, and on a perishable it may also be written off. `expiry_risk` is the
        share of surplus units expected to reach expiry rather than sell later. At
        the default of 1.0 every surplus unit is assumed lost, which is the right
        reading for a one-day shelf life and too pessimistic for a longer one. The
        reorder engine passes a risk estimated from shelf life and forecast demand;
        this static default only sets the starting quantile.
        """
        if not 0.0 <= expiry_risk <= 1.0:
            raise ValueError(f"expiry_risk must be in [0, 1], got {expiry_risk}")
        overage = self.overstock + self.waste * expiry_risk
        return self.understock / (self.understock + overage)


class SupplyConfig(BaseModel):
    perishability_profiles: dict[str, PerishabilityProfile]
    defaults: SupplyDefaults
    costs: CostConfig
    category_profiles: dict[int, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _profiles_exist(self) -> SupplyConfig:
        known = set(self.perishability_profiles)
        if self.defaults.profile not in known:
            raise ValueError(f"defaults.profile {self.defaults.profile!r} is not a known profile")
        unknown = {name for name in self.category_profiles.values() if name not in known}
        if unknown:
            raise ValueError(f"category_profiles reference unknown profiles: {sorted(unknown)}")
        return self

    def profile_for(self, first_category_id: int | None) -> PerishabilityProfile:
        name = (
            self.category_profiles.get(first_category_id, self.defaults.profile)
            if first_category_id is not None
            else self.defaults.profile
        )
        return self.perishability_profiles[name]


class Settings(BaseSettings):
    """Environment-level knobs. Everything domain-shaped lives in the YAML files."""

    model_config = SettingsConfigDict(env_prefix="FRESH_", extra="ignore")

    config_dir: Path = CONFIG_DIR
    seed: int = 7
    log_level: str = "INFO"


def _load_yaml(path: Path) -> dict:
    with path.open() as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} did not parse to a mapping")
    return loaded


@lru_cache(maxsize=1)
def settings() -> Settings:
    return Settings()


@lru_cache(maxsize=1)
def data_config() -> DataConfig:
    config = DataConfig(**_load_yaml(settings().config_dir / "data.yaml"))
    return config.model_copy(update={"paths": config.paths.resolved()})


@lru_cache(maxsize=1)
def supply_config() -> SupplyConfig:
    return SupplyConfig(**_load_yaml(settings().config_dir / "supply.yaml"))
