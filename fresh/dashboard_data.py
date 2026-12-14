"""Everything the dashboard reads, and the arithmetic it does on the way.

The dashboard never retrains and never runs the simulator. It reads the tables and
facts files the earlier phases committed, so the deployed app needs no raw data, no
model files and no LightGBM. That is a deliberate constraint rather than a shortcut:
`data/` and `models/` are gitignored, so anything the app needed from them would be
missing on the host it is deployed to.

The split between this module and `fresh/dashboard.py` is the split between numbers
and pixels. Nothing here imports Streamlit, so every figure the page shows can be
checked by a test without a browser.

**No number in the dashboard is typed in.** Every value on the page comes out of a
function here, which reads it out of an artefact a run produced. The house rule is
that a number in the UI must have been produced by a run; keeping the reading in one
module is how that rule is enforced rather than remembered.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from fresh import charts
from fresh.config import REPO_ROOT, CostConfig, supply_config

# The artefacts the page cannot be drawn without. Checked up front so a missing
# file becomes one clear sentence rather than four tracebacks half way down.
REQUIRED_ARTIFACTS = (
    "tuning_facts.json",
    "tuning_confirmation_eval.csv",
    "tuning_summary.csv",
    "simulation_facts_eval.json",
    "simulation_sweep_eval.csv",
    "simulation_policies_eval.csv",
    "simulation_matched_fill_eval.csv",
)

DEFAULT_TABLES = REPO_ROOT / "reports" / "tables"

# Policy order and colours follow the report figures, so a visitor who came from the
# README sees the same rule in the same colour.
POLICY_ORDER = ("last_week", "mean_plus_safety", "newsvendor_raw", "newsvendor_recovered")
POLICY_COLOURS = {
    "last_week": charts.MUTED,
    "mean_plus_safety": charts.WARN,
    "newsvendor_raw": "#1d4ed8",
    "newsvendor_recovered": charts.ACCENT,
}

# Where a rule's dial sits today, where that is a single number for the whole shelf.
# The two newsvendor rules read a critical ratio computed per product, so today's
# setting is not one point on their dial and no marker is drawn for them.
SHIPPED_SETTING: dict[str, float | None] = {
    "last_week": 1.0,
    "mean_plus_safety": 1.0,
    "newsvendor_raw": None,
    "newsvendor_recovered": None,
}


@dataclass(frozen=True)
class Dial:
    """How one rule's dial is described to someone who is not a data scientist."""

    name: str
    label: str
    unit: str
    axis_title: str
    help_text: str


DIALS = {
    "safety_days": Dial(
        name="safety_days",
        label="Extra days of cover",
        unit="days",
        axis_title="Extra days of cover ordered on top of the average forecast",
        help_text=(
            "How much stock to order beyond the average forecast, counted in days of "
            "demand. Below zero means ordering less than the forecast, which works "
            "here because yesterday's stock is still on the shelf this morning."
        ),
    ),
    "service_level": Dial(
        name="service_level",
        label="Service level",
        unit="percentile",
        axis_title="Service level: the share of possible demand the order aims to cover",
        help_text=(
            "The order covers this share of the demand the forecast thinks is "
            "possible. Higher means fuller shelves and more thrown away."
        ),
    ),
    "multiplier": Dial(
        name="multiplier",
        label="Multiple of last week's sales",
        unit="x",
        axis_title="Order size as a multiple of the same weekday last week",
        help_text=(
            "The rule of thumb: order what sold on the same weekday last week, times this number."
        ),
    ),
}

COST_PARTS = (
    ("lost", "Demand that found an empty shelf"),
    ("waste", "Stock thrown away at expiry"),
    ("holding", "Stock held overnight"),
)
COST_PART_COLOURS = {
    "Demand that found an empty shelf": charts.BAD,
    "Stock thrown away at expiry": charts.WARN,
    "Stock held overnight": charts.MUTED,
}


@dataclass(frozen=True)
class Headline:
    """The one result the page is built around: what fitting the dial was worth."""

    policy: str
    label: str
    dial: Dial
    setting: float
    cost_before: float
    cost_after: float
    saving: float
    fill_rate: float
    waste_rate: float
    fill_rate_before: float
    waste_rate_before: float
    series: int
    days: int
    first_day: str
    last_day: str
    tuned_on: tuple[str, ...]
    reported_on: str
    fold_cost: float


@dataclass(frozen=True)
class DialPoint:
    """One setting of one rule, priced through the shelf for the whole week."""

    setting: float
    cost_per_unit_demand: float
    fill_rate: float
    waste_rate: float
    lost_units: float
    wasted_units: float
    mean_stock_units: float
    demand_units: float
    series: int
    days: int


@dataclass(frozen=True)
class PolicyRow:
    """One ordering rule, before and after its dial was fitted."""

    policy: str
    label: str
    dial: Dial
    setting: float
    cost_before: float
    cost_after: float
    saving: float
    fill_rate: float
    waste_rate: float
    held_up: bool


@dataclass(frozen=True)
class Layer:
    """One rung of the tuning ladder, and what it bought."""

    step: int
    label: str
    tried: str
    setting: str
    cost_per_unit_demand: float
    saving: float
    trials: int
    measured_against: str
    composes: bool


class ArtifactsMissing(RuntimeError):
    """Raised when the committed result tables are not where the app expects them."""


def missing_artifacts(root: Path = DEFAULT_TABLES) -> tuple[str, ...]:
    return tuple(name for name in REQUIRED_ARTIFACTS if not (root / name).is_file())


def read_facts(name: str, root: Path = DEFAULT_TABLES) -> dict[str, Any]:
    path = root / name
    if not path.is_file():
        raise ArtifactsMissing(f"{path} is not there; run the pipeline that writes it")
    with path.open() as handle:
        loaded: dict[str, Any] = json.load(handle)
    return loaded


def read_table(name: str, root: Path = DEFAULT_TABLES) -> pl.DataFrame:
    path = root / name
    if not path.is_file():
        raise ArtifactsMissing(f"{path} is not there; run the pipeline that writes it")
    return pl.read_csv(path)


def _dial(name: str) -> Dial:
    if name not in DIALS:
        raise ArtifactsMissing(f"no plain-English description for the dial {name!r}")
    return DIALS[name]


def headline(root: Path = DEFAULT_TABLES) -> Headline:
    """The recommended rule, as the one evaluation read scored it."""
    facts = read_facts("tuning_facts.json", root)
    confirmation = facts["confirmation"]
    best = confirmation["recommended"]
    tuned = facts["service_level"][best["policy"]]
    return Headline(
        policy=best["policy"],
        label=best["label"],
        dial=_dial(best["dial"]),
        setting=float(best["tuned_setting"]),
        cost_before=float(best["eval_cost_shipped"]),
        cost_after=float(best["eval_cost_tuned"]),
        saving=float(best["saving_against_shipped"]),
        fill_rate=float(best["eval_fill_rate_tuned"]),
        waste_rate=float(best["eval_waste_rate_tuned"]),
        fill_rate_before=float(best["eval_fill_rate_shipped"]),
        waste_rate_before=float(best["eval_waste_rate_shipped"]),
        series=int(confirmation["series"]),
        days=int(confirmation["days"]),
        first_day=str(confirmation["first_day"]),
        last_day=str(confirmation["last_day"]),
        tuned_on=tuple(str(fold) for fold in facts["tuned_on"]),
        reported_on=str(facts["reported_on"]),
        fold_cost=float(tuned["cost_per_unit_demand"]),
    )


def policy_rows(root: Path = DEFAULT_TABLES) -> list[PolicyRow]:
    """All four ordering rules, in the order the report figures use."""
    table = read_table("tuning_confirmation_eval.csv", root)
    by_policy = {row["policy"]: row for row in table.iter_rows(named=True)}
    rows = []
    for policy in POLICY_ORDER:
        if policy not in by_policy:
            continue
        row = by_policy[policy]
        rows.append(
            PolicyRow(
                policy=policy,
                label=str(row["label"]),
                dial=_dial(str(row["dial"])),
                setting=float(row["tuned_setting"]),
                cost_before=float(row["eval_cost_shipped"]),
                cost_after=float(row["eval_cost_tuned"]),
                saving=float(row["saving_against_shipped"]),
                fill_rate=float(row["eval_fill_rate_tuned"]),
                waste_rate=float(row["eval_waste_rate_tuned"]),
                held_up=bool(row["held_up"]),
            )
        )
    return rows


def dial_points(policy: str, root: Path = DEFAULT_TABLES) -> list[DialPoint]:
    """Every setting of one rule that the committed sweep actually priced.

    The dashboard moves between these points and never between them: a cost read off
    a straight line drawn between two simulated settings is a number no run produced,
    and this project does not show those.
    """
    table = read_table("simulation_sweep_eval.csv", root).filter(pl.col("policy") == policy)
    if table.height == 0:
        raise ArtifactsMissing(f"the committed sweep has no settings for {policy!r}")
    points = [
        DialPoint(
            setting=float(row["setting"]),
            cost_per_unit_demand=float(row["cost_per_unit_demand"]),
            fill_rate=float(row["fill_rate"]),
            waste_rate=float(row["waste_rate"]),
            lost_units=float(row["lost_units"]),
            wasted_units=float(row["wasted_units"]),
            mean_stock_units=float(row["mean_stock_units"]),
            demand_units=float(row["demand_units"]),
            series=int(row["series"]),
            days=int(row["days"]),
        )
        for row in table.iter_rows(named=True)
    ]
    # polars makes no promise about the order rows come back in, and a dial drawn out
    # of order is a zigzag rather than a curve.
    return sorted(points, key=lambda point: point.setting)


def cheapest_point(points: list[DialPoint]) -> DialPoint:
    return min(points, key=lambda point: point.cost_per_unit_demand)


def cost_split(point: DialPoint, costs: CostConfig | None = None) -> dict[str, float]:
    """The three things the week's cost is made of, per unit of demand.

    The simulator reports the units; the ratios in `configs/supply.yaml` turn them
    into cost. Splitting it here rather than storing a split keeps one definition of
    the cost, and `cost_split_matches_total` checks the parts add back up.
    """
    ratios = costs or supply_config().costs
    stock_unit_days = point.mean_stock_units * point.series * point.days
    return {
        "lost": point.lost_units * ratios.understock / point.demand_units,
        "waste": point.wasted_units * ratios.waste / point.demand_units,
        "holding": stock_unit_days * ratios.overstock / point.demand_units,
    }


def cost_split_matches_total(point: DialPoint, costs: CostConfig | None = None) -> bool:
    parts = cost_split(point, costs)
    return math.isclose(sum(parts.values()), point.cost_per_unit_demand, rel_tol=1e-6)


def layers(root: Path = DEFAULT_TABLES) -> list[Layer]:
    """The three tuning layers, cheapest-to-search first, as the summary recorded them."""
    table = read_table("tuning_summary.csv", root).filter(pl.col("step") > 0)
    rows = [
        Layer(
            step=int(row["step"]),
            label=str(row["label"]).removeprefix("+ ").strip(),
            tried=str(row["tried"]),
            setting=str(row["setting"]),
            cost_per_unit_demand=float(row["cost_per_unit_demand"]),
            # The summary stores the change as a signed share of the row it is
            # measured against; the page talks about savings, so flip the sign once.
            saving=-float(row["change"]),
            trials=int(row["trials"]),
            measured_against=str(row["measured_against"]),
            composes=bool(row["composes"]),
        )
        for row in table.iter_rows(named=True)
    ]
    return sorted(rows, key=lambda layer: layer.step)


def matched_fill(root: Path = DEFAULT_TABLES) -> pl.DataFrame:
    """Waste against demand met, for every rule, at fill rates they can all reach."""
    table = read_table("simulation_matched_fill_eval.csv", root)
    order = {policy: index for index, policy in enumerate(POLICY_ORDER)}
    return (
        table.with_columns(pl.col("policy").replace_strict(order, default=99).alias("_order"))
        .sort(["_order", "fill_rate"])
        .drop("_order")
    )


def shipped_point(policy: str, points: list[DialPoint]) -> DialPoint | None:
    """The setting in use before tuning, where the rule has a single one."""
    setting = SHIPPED_SETTING.get(policy)
    if setting is None:
        return None
    for point in points:
        if math.isclose(point.setting, setting, rel_tol=1e-9, abs_tol=1e-9):
            return point
    return None


def simulation_scope(root: Path = DEFAULT_TABLES) -> dict[str, Any]:
    """How wide the held-out test was, for the line that says so on the page."""
    facts = read_facts("simulation_facts_eval.json", root)
    return {
        "series": int(facts["series"]),
        "days": int(facts["days"]),
        "first_day": str(facts["first_day"]),
        "last_day": str(facts["last_day"]),
        "total_demand_units": float(facts["total_demand_units"]),
        "shelf_life_days": int(facts["plan"]["shelf_life_days"]),
        "lead_time_days": int(facts["plan"]["lead_time_days"]),
        "case_pack": float(facts["plan"]["case_pack"]),
        "trusted_quantile_floor": float(facts["trusted_quantile_floor"]),
    }


def pack_note(root: Path = DEFAULT_TABLES) -> dict[str, Any]:
    """What the case-pack layer found, which is reported and deliberately not adopted."""
    facts = read_facts("tuning_facts.json", root)
    recommended = facts["recommended_policy"]
    supply = facts["supply"][recommended]
    return {
        "case_pack": float(supply["case_pack"]),
        "saving": float(supply["saving_against_shipped"]),
        "ranking_is_stable": bool(facts["pack_crosscheck"]["ranking_is_stable"]),
        "packs": tuple(float(pack) for pack in facts["pack_crosscheck"]["packs"]),
    }


def floor_note(root: Path = DEFAULT_TABLES) -> dict[str, Any]:
    """Where the cheapest newsvendor setting sits against the calibration floor."""
    facts = read_facts("tuning_facts.json", root)
    tuned = facts["service_level"]["newsvendor_recovered"]
    return {
        "floor": float(facts["trusted_quantile_floor"]),
        "unconstrained_setting": float(tuned["unconstrained_setting"]),
        "unconstrained_cost": float(tuned["unconstrained_cost"]),
        "unconstrained_trusted": bool(tuned["unconstrained_trusted"]),
        "constrained_setting": float(tuned["setting"]),
        "constrained_cost": float(tuned["cost_per_unit_demand"]),
    }


def model_note(root: Path = DEFAULT_TABLES) -> dict[str, Any]:
    """What the expensive layer bought, for the method details."""
    facts = read_facts("tuning_facts.json", root)
    model = next(iter(facts["model"].values()))
    return {
        "saving": float(model["saving_against_shipped"]),
        "trials": int(model["trials"]),
        "cost_per_unit_demand": float(model["cost_per_unit_demand"]),
        "shipped_cost": float(model["shipped_cost"]),
        "pinball_mean": float(model["pinball_mean"]),
        "shipped_pinball": float(model["shipped_pinball"]),
        "params": dict(model["params"]),
        "shipped_params": dict(model["shipped_params"]),
    }


def cost_ratios() -> dict[str, float]:
    """The assumed cost ratios, named in plain words. Ratios, never currency."""
    costs = supply_config().costs
    return {
        "A unit of demand that found an empty shelf": costs.understock,
        "A unit thrown away at expiry": costs.waste,
        "A unit held overnight": costs.overstock,
    }


def as_percent(value: float, places: int = 1) -> str:
    return f"{value * 100:.{places}f}%"


def as_cost(value: float, places: int = 4) -> str:
    """Cost per unit of demand. A ratio, so it never carries a currency symbol."""
    return f"{value:.{places}f}"


def as_setting(value: float, dial: Dial) -> str:
    if dial.name == "safety_days":
        return f"{value:+.3f} days"
    if dial.name == "multiplier":
        return f"x{value:.3f}"
    return f"{value:.3f}"


def as_cover_phrase(value: float, dial: Dial) -> str:
    """The same setting written as part of a sentence rather than as a label."""
    if dial.name == "safety_days":
        direction = "minus" if value < 0 else "plus"
        return f"{direction} {abs(value):.2f} days of cover"
    if dial.name == "multiplier":
        return f"times {value:.3f}"
    return f"at the {value:.1%} service level"


def as_count(value: float) -> str:
    return f"{value:,.0f}"
