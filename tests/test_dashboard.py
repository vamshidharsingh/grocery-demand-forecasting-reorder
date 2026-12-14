"""Tests for the dashboard's reading layer.

The dashboard's failure mode is not a crash, it is a wrong number on a page a
recruiter is looking at. So these tests are mostly about the arithmetic between the
committed tables and the page: that the cost split adds back up to the cost the
simulator reported, that the dial's settings come out in order, that a missing table
is reported rather than half-drawn, and that no figure on the page is typed in.

The fixtures here are synthetic, shaped like the committed tables rather than copied
from them, so the tests never depend on the real dataset having been downloaded.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fresh import dashboard_data as data
from fresh.config import REPO_ROOT, CostConfig

COSTS = CostConfig(understock=1.0, overstock=0.05, waste=0.35)

SWEEP_HEADER = (
    "policy,label,setting,series,days,demand_units,sold_units,lost_units,received_units,"
    "wasted_units,fill_rate,lost_rate,waste_rate,mean_stock_units,relative_cost,"
    "cost_per_unit_demand"
)


def _sweep_row(
    policy: str,
    label: str,
    setting: float,
    lost: float,
    wasted: float,
    mean_stock: float,
    demand: float = 1000.0,
    series: int = 10,
    days: int = 5,
) -> str:
    """One swept setting, with its cost worked out the way the simulator works it out."""
    relative = (
        lost * COSTS.understock
        + wasted * COSTS.waste
        + mean_stock * series * days * COSTS.overstock
    )
    return ",".join(
        str(value)
        for value in (
            policy,
            label,
            setting,
            series,
            days,
            demand,
            demand - lost,
            lost,
            demand,
            wasted,
            (demand - lost) / demand,
            lost / demand,
            wasted / demand,
            mean_stock,
            relative,
            relative / demand,
        )
    )


@pytest.fixture
def tables(tmp_path: Path) -> Path:
    """A miniature of `reports/tables`, with every artefact the dashboard reads."""
    root = tmp_path / "tables"
    root.mkdir()
    (root / "simulation_sweep_eval.csv").write_text(
        "\n".join(
            [
                SWEEP_HEADER,
                # Written out of order on purpose: polars makes no promise about the
                # order a grouped write comes back in, and the dial has to sort.
                _sweep_row(
                    "mean_plus_safety", "Average forecast plus safety stock", 1.0, 5, 90, 3
                ),
                _sweep_row(
                    "mean_plus_safety", "Average forecast plus safety stock", -0.25, 30, 18, 1
                ),
                _sweep_row(
                    "mean_plus_safety", "Average forecast plus safety stock", 0.0, 15, 60, 2
                ),
                _sweep_row("newsvendor_raw", "Newsvendor on recorded sales", 0.5, 36, 20, 1),
                _sweep_row("newsvendor_raw", "Newsvendor on recorded sales", 0.9, 8, 85, 3),
            ]
        )
        + "\n"
    )
    (root / "simulation_matched_fill_eval.csv").write_text(
        "policy,label,fill_rate,waste_rate\n"
        "mean_plus_safety,Average forecast plus safety stock,0.97,0.019\n"
        "last_week,Order last week's sales,0.97,0.147\n"
    )
    (root / "simulation_policies_eval.csv").write_text(SWEEP_HEADER + "\n")
    (root / "simulation_facts_eval.json").write_text(
        json.dumps(
            {
                "split": "eval",
                "series": 10,
                "days": 5,
                "first_day": "2024-06-26",
                "last_day": "2024-06-30",
                "total_demand_units": 1000.0,
                "plan": {"shelf_life_days": 3, "lead_time_days": 1, "case_pack": 1.0},
                "trusted_quantile_floor": 0.5,
            }
        )
    )
    confirmation_rows = [
        {
            "policy": "mean_plus_safety",
            "label": "Average forecast plus safety stock",
            "dial": "safety_days",
            "tuned_setting": -0.26,
            "fold_cost": 0.089,
            "eval_cost_shipped": 0.146,
            "eval_cost_tuned": 0.084,
            "eval_fill_rate_shipped": 0.9935,
            "eval_fill_rate_tuned": 0.9697,
            "eval_waste_rate_shipped": 0.08,
            "eval_waste_rate_tuned": 0.0185,
            "saving_against_shipped": 0.4263,
            "held_up": True,
        },
        {
            "policy": "newsvendor_raw",
            "label": "Newsvendor on recorded sales",
            "dial": "service_level",
            "tuned_setting": 0.52,
            "fold_cost": 0.094,
            "eval_cost_shipped": 0.1035,
            "eval_cost_tuned": 0.0879,
            "eval_fill_rate_shipped": 0.9846,
            "eval_fill_rate_tuned": 0.9663,
            "eval_waste_rate_shipped": 0.0414,
            "eval_waste_rate_tuned": 0.0202,
            "saving_against_shipped": 0.1506,
            "held_up": True,
        },
    ]
    columns = list(confirmation_rows[0])
    (root / "tuning_confirmation_eval.csv").write_text(
        ",".join(columns)
        + "\n"
        + "".join(
            ",".join(
                str(row[name]).lower() if name == "held_up" else str(row[name]) for name in columns
            )
            + "\n"
            for row in confirmation_rows
        )
    )
    (root / "tuning_summary.csv").write_text(
        "step,layer,label,tried,setting,cost_per_unit_demand,fill_rate,waste_rate,trials,"
        "change,measured_against,composes\n"
        "0,shipped,Phase 5 settings,critical ratio,critical ratio,0.1587,0.992,0.0888,0,0.0,"
        "the settings Phase 5 shipped,true\n"
        "1,service_level,+ service level,safety days over the folds,safety_days -0.260,"
        "0.0893,0.965,0.0192,60,-0.4376,the row above,true\n"
        "2,supply,+ case pack and order cap,case pack and cap,case_pack 0.633,0.0873,0.959,"
        "0.0121,40,-0.0216,the row above,true\n"
        "3,model,+ model hyperparameters,six parameters,num_leaves 43,0.0883,0.966,0.0184,8,"
        "-0.0109,the shipped model under the same settings,false\n"
    )
    (root / "tuning_facts.json").write_text(
        json.dumps(
            {
                "tuned_on": ["fold_1", "fold_2", "fold_3"],
                "reported_on": "eval",
                "trusted_quantile_floor": 0.5,
                "plan": {"shelf_life_days": 3, "lead_time_days": 1, "case_pack": 1.0},
                "recommended_policy": "mean_plus_safety",
                "recommended_setting": {"dial": "safety_days", "value": -0.26},
                "service_level": {
                    "mean_plus_safety": {"cost_per_unit_demand": 0.0893},
                    "newsvendor_recovered": {
                        "setting": 0.5007,
                        "cost_per_unit_demand": 0.0950,
                        "unconstrained_setting": 0.3297,
                        "unconstrained_cost": 0.0899,
                        "unconstrained_trusted": False,
                    },
                },
                "supply": {
                    "mean_plus_safety": {"case_pack": 0.633, "saving_against_shipped": 0.0216}
                },
                "model": {
                    "lgbm_recovered_conformal": {
                        "saving_against_shipped": 0.0109,
                        "trials": 8,
                        "cost_per_unit_demand": 0.08829,
                        "shipped_cost": 0.08926,
                        "pinball_mean": 0.1201,
                        "shipped_pinball": 0.1223,
                        "params": {"num_leaves": 43},
                        "shipped_params": {"num_leaves": 63},
                    }
                },
                "pack_crosscheck": {"packs": [0.633, 1.0], "ranking_is_stable": True},
                "confirmation": {
                    "split": "eval",
                    "series": 10,
                    "days": 5,
                    "first_day": "2024-06-26",
                    "last_day": "2024-06-30",
                    "recommended": confirmation_rows[0],
                    "held_up_everywhere": True,
                },
            }
        )
    )
    return root


def test_every_required_artifact_is_named_in_the_fixture(tables: Path) -> None:
    assert data.missing_artifacts(tables) == ()


def test_a_missing_table_is_reported_rather_than_half_drawn(tables: Path) -> None:
    (tables / "tuning_summary.csv").unlink()
    assert data.missing_artifacts(tables) == ("tuning_summary.csv",)
    with pytest.raises(data.ArtifactsMissing):
        data.layers(tables)


def test_the_headline_is_the_recommended_rule_on_the_held_out_week(tables: Path) -> None:
    head = data.headline(tables)
    assert head.policy == "mean_plus_safety"
    assert head.dial.name == "safety_days"
    assert head.cost_before == pytest.approx(0.146)
    assert head.cost_after == pytest.approx(0.084)
    assert head.saving == pytest.approx(0.4263)
    assert head.tuned_on == ("fold_1", "fold_2", "fold_3")
    assert head.reported_on == "eval"


def test_the_dial_comes_out_sorted_whatever_order_the_table_was_written_in(
    tables: Path,
) -> None:
    points = data.dial_points("mean_plus_safety", tables)
    assert [point.setting for point in points] == [-0.25, 0.0, 1.0]


def test_the_dial_refuses_a_rule_the_sweep_never_priced(tables: Path) -> None:
    with pytest.raises(data.ArtifactsMissing):
        data.dial_points("last_week", tables)


def test_the_cost_split_adds_back_up_to_the_cost_the_simulator_reported(
    tables: Path,
) -> None:
    for policy in ("mean_plus_safety", "newsvendor_raw"):
        for point in data.dial_points(policy, tables):
            assert data.cost_split_matches_total(point, COSTS)


def test_the_cost_split_names_the_three_things_the_simulator_charges_for(
    tables: Path,
) -> None:
    point = data.dial_points("mean_plus_safety", tables)[0]
    split = data.cost_split(point, COSTS)
    assert set(split) == {key for key, _ in data.COST_PARTS}
    # 30 units of demand lost at a cost of 1.0 each, over 1000 units of demand.
    assert split["lost"] == pytest.approx(0.03)


def test_the_cheapest_setting_is_the_cheapest_setting(tables: Path) -> None:
    points = data.dial_points("mean_plus_safety", tables)
    assert data.cheapest_point(points).setting == -0.25


def test_the_shipped_marker_is_drawn_only_where_one_number_describes_it(
    tables: Path,
) -> None:
    safety = data.dial_points("mean_plus_safety", tables)
    assert data.shipped_point("mean_plus_safety", safety) is not None
    # The newsvendor rules work their setting out per product, so there is no single
    # point on the dial to mark and the page must not invent one.
    newsvendor = data.dial_points("newsvendor_raw", tables)
    assert data.shipped_point("newsvendor_raw", newsvendor) is None


def test_the_ladder_drops_the_starting_point_and_flips_the_sign_once(tables: Path) -> None:
    rows = data.layers(tables)
    assert [row.step for row in rows] == [1, 2, 3]
    assert rows[0].saving == pytest.approx(0.4376)
    assert rows[0].composes
    # The model row is a controlled comparison rather than a fourth rung, and the
    # summary says so; the page has to keep saying so.
    assert not rows[-1].composes
    assert rows[-1].measured_against == "the shipped model under the same settings"


def test_the_rules_come_out_in_the_order_the_report_figures_use(tables: Path) -> None:
    rows = data.policy_rows(tables)
    assert [row.policy for row in rows] == ["mean_plus_safety", "newsvendor_raw"]
    assert rows[0].dial.name == "safety_days"
    assert rows[1].dial.name == "service_level"
    assert all(row.held_up for row in rows)


def test_the_untrusted_optimum_is_carried_through_as_untrusted(tables: Path) -> None:
    note = data.floor_note(tables)
    assert note["unconstrained_setting"] < note["floor"]
    assert not note["unconstrained_trusted"]
    # The setting that is actually quoted sits at or above the floor.
    assert note["constrained_setting"] >= note["floor"]


def test_a_dial_with_no_plain_english_description_is_an_error(tables: Path) -> None:
    text = (tables / "tuning_confirmation_eval.csv").read_text()
    (tables / "tuning_confirmation_eval.csv").write_text(text.replace("safety_days", "mystery"))
    with pytest.raises(data.ArtifactsMissing):
        data.policy_rows(tables)


def test_percentages_and_costs_are_written_the_way_the_page_writes_them() -> None:
    assert data.as_percent(0.4263294) == "42.6%"
    assert data.as_percent(0.9697493, 2) == "96.97%"
    assert data.as_cost(0.0839857) == "0.0840"
    assert data.as_count(379862.054) == "379,862"
    assert data.as_setting(-0.2598, data.DIALS["safety_days"]) == "-0.260 days"
    assert data.as_cover_phrase(-0.2598, data.DIALS["safety_days"]) == "minus 0.26 days of cover"


def test_costs_are_never_rendered_as_currency() -> None:
    """A ratio with a currency symbol in front of it is a claim the data cannot make."""
    rendered = data.as_cost(0.084) + data.as_percent(0.42)
    assert not any(symbol in rendered for symbol in "$£€¥")


def test_no_result_is_typed_into_the_page() -> None:
    """Every figure shown must come out of an artefact, not out of the source.

    The house rule is that a number in the UI was produced by a run. The cheapest way
    to keep it is to check that the headline figures are nowhere in the modules.
    """
    typed = ("42.6", "0.0840", "96.97", "0.1464", "43.8", "-0.260")
    for module in ("fresh/dashboard.py", "fresh/dashboard_data.py"):
        source = (REPO_ROOT / module).read_text()
        for number in typed:
            assert number not in source, f"{number} is typed into {module}"


def test_the_page_renders_end_to_end_on_synthetic_tables(tables: Path) -> None:
    """A smoke test with a real Streamlit runtime, on the fixture rather than the dataset.

    Everything above checks the numbers. This checks that the page draws at all: that
    every chart compiles, every container key resolves and no section raises on data
    it has never seen.
    """
    from streamlit.testing.v1 import AppTest

    script = (
        "from pathlib import Path\n"
        "from fresh.dashboard import main\n"
        f"main(Path({str(tables)!r}))\n"
    )
    app = AppTest.from_string(script, default_timeout=120).run()
    assert not app.exception
    assert app.selectbox.values == ["Average forecast plus safety stock"]
    assert "42.6%" in "".join(block.value for block in app.markdown)
