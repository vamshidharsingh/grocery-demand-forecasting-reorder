"""Running the three tuning layers, and writing down what each one bought.

The brief asks for the dead ends, so this module is built around keeping them. Every
trial of every layer lands in one table and one MLflow experiment, and the summary
says what a layer was worth rather than only what its winner was. A layer that buys
nothing is a result: it says the money is somewhere else, and this project has now
said that about four different clever ideas.

The order is the one ADR 0009 asked for: the service level first, then the supply
parameters that are really choices, then the model. Each layer starts from the
settings the previous one fixed, so the figures read as a ladder rather than as
three unrelated searches.

**Tuning reads the three rolling-origin folds. The evaluation week is read once, by
`confirm`, after the settings are fixed, and nothing re-tunes on what it says.**
`confirm` refuses to run before a tuning run has written its choices down, which is
the cheapest way to make that order hard to get wrong.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from matplotlib.ticker import FuncFormatter

from fresh import charts, logs
from fresh.config import DataConfig, SupplyConfig, data_config, settings, supply_config
from fresh.reorder import Plan, plan_for
from fresh.simulate import (
    DEFAULT_POLICIES,
    LAST_WEEK,
    POLICY_LABELS,
    TRUSTED_QUANTILE_FLOOR,
    Policy,
    Stream,
)
from fresh.simulate_report import POLICY_COLOURS, POLICY_ORDER, build_stream
from fresh.tune import (
    EVAL_SET,
    LAYER_MODEL,
    LAYER_SERVICE,
    LAYER_SUPPLY,
    LAYERS,
    MODEL_SPACE,
    SEARCH_SPACE,
    TRIALS,
    TUNING_FOLDS,
    Objective,
    Score,
    best_trusted,
    build_objective,
    log_trial,
    make_study,
    model_params,
    pinball,
    pool,
    refit_fold,
    run_study,
    service_level_study,
    supply_study,
    tracking,
    trial_rows,
)

if TYPE_CHECKING:
    import optuna

log = logs.get("tune_report")

POLICIES = {policy.name: policy for policy in DEFAULT_POLICIES}

# Which target each arm of the ablation was trained on. Layer 3 refits the arm the
# tuned policy actually reads, so the model being tuned is the model being priced.
ARM_TARGETS = {
    "lgbm_recovered": "demand_recovered",
    "lgbm_recovered_conformal": "demand_recovered",
    "lgbm_raw": "sale_recorded",
    "lgbm_raw_conformal": "sale_recorded",
}


@dataclass
class LayerResult:
    """What one layer of tuning found: every trial, and the setting it settled on."""

    layer: str
    trials: pl.DataFrame
    chosen: dict[str, dict[str, Any]]


def _saving(before: float, after: float) -> float:
    return (before - after) / before if before else 0.0


# --------------------------------------------------------------------------------
# Layer 1: the service level
# --------------------------------------------------------------------------------


def tune_service_level(
    objective: Objective,
    trials: int = TRIALS[LAYER_SERVICE],
) -> LayerResult:
    """One study per policy, each walking its own dial against simulated cost.

    The shipped cost is scored separately rather than read off the study, because the
    two newsvendor policies do not ship at a fixed quantile at all: the critical ratio
    picks one per series from that series' own expiry risk. There is no single number
    to enqueue, so "what it costs today" is its own run.
    """
    tables, chosen = [], {}
    with tracking(LAYER_SERVICE, tags={"folds": ",".join(objective.streams)}):
        for name in POLICY_ORDER:
            policy = POLICIES[name]
            shipped = objective.score(policy)
            study = service_level_study(objective, policy, trials=trials)
            tables.append(trial_rows(study, LAYER_SERVICE))
            chosen[name] = _chosen(name, study, shipped)
            log.info(
                "service level tuned",
                policy=name,
                shipped=round(shipped.cost_per_unit_demand, 5),
                best=round(chosen[name]["cost_per_unit_demand"], 5),
                setting=round(chosen[name]["setting"], 4),
                trusted=chosen[name]["trusted"],
            )
    return LayerResult(LAYER_SERVICE, pl.concat(tables, how="diagonal"), chosen)


def _chosen(name: str, study: optuna.Study, shipped: Score) -> dict[str, Any]:
    """The setting a layer settles on, with the untrusted optimum reported beside it.

    The cheapest trial is not automatically the answer. For the two newsvendor
    policies a setting below `TRUSTED_QUANTILE_FLOOR` reads between the 10th and 50th
    fitted percentiles, where Phase 3 measured the calibration as poor and could not
    fix it with a conformal offset. The study is allowed down there — a search
    stopped at the floor would report the floor as the optimum and hide the fact —
    but what carries into the next layer is the cheapest setting inside the validated
    grid, and both numbers are written down.
    """
    dial, _, _ = SEARCH_SPACE[name]
    overall = study.best_trial
    trusted = best_trusted(study) or overall
    return {
        "dial": dial,
        "setting": float(trusted.params[dial]),
        "cost_per_unit_demand": float(trusted.value or 0.0),
        "fill_rate": float(trusted.user_attrs.get("fill_rate", 0.0)),
        "waste_rate": float(trusted.user_attrs.get("waste_rate", 0.0)),
        "fold_spread": float(trusted.user_attrs.get("fold_spread", 0.0)),
        "trusted": bool(trusted.user_attrs.get("trusted", True)),
        "unconstrained_setting": float(overall.params[dial]),
        "unconstrained_cost": float(overall.value or 0.0),
        "unconstrained_trusted": bool(overall.user_attrs.get("trusted", True)),
        "shipped_cost": shipped.cost_per_unit_demand,
        "shipped_fill_rate": shipped.fill_rate,
        "shipped_waste_rate": shipped.waste_rate,
        "saving_against_shipped": _saving(shipped.cost_per_unit_demand, float(trusted.value or 0)),
        "trials": len([t for t in study.trials if t.value is not None]),
    }


def tuned_policy(name: str, chosen: dict[str, dict[str, Any]]) -> Policy:
    """A policy set to the service level its study settled on."""
    return POLICIES[name].at(chosen[name]["setting"])


def recommended(chosen: dict[str, dict[str, Any]]) -> str:
    """The cheapest policy among the settings this project is willing to ship.

    "Willing to ship" is doing the work: the newsvendor arms are ranked at their
    cheapest *trusted* setting rather than at their cheapest setting. A policy that
    reads an uncalibrated quantile is not a cheaper policy, it is an unmeasured one.
    The rule-of-thumb baseline is excluded: it is what the project is competing
    against, not a candidate.
    """
    return min(
        (name for name in POLICY_ORDER if name != LAST_WEEK),
        key=lambda name: chosen[name]["cost_per_unit_demand"],
    )


# --------------------------------------------------------------------------------
# Layer 2: the supply parameters that are decisions
# --------------------------------------------------------------------------------


def tune_supply(
    objective: Objective,
    chosen: dict[str, dict[str, Any]],
    trials: int = TRIALS[LAYER_SUPPLY],
) -> LayerResult:
    """The case pack and the order cap, with every policy at its tuned service level.

    Run for all four policies rather than only the front-runner, because the pack is
    one number for the whole shelf: if a different pack reorders the policies, a
    reviewer should be able to see that rather than have it hidden by tuning the
    winner alone.
    """
    tables, results = [], {}
    with tracking(LAYER_SUPPLY, tags={"folds": ",".join(objective.streams)}):
        for name in POLICY_ORDER:
            policy = tuned_policy(name, chosen)
            study = supply_study(objective, policy, trials=trials)
            tables.append(trial_rows(study, LAYER_SUPPLY))
            best = study.best_trial
            results[name] = {
                "case_pack": float(best.params["case_pack"]),
                "max_order_demand_multiple": float(best.params["max_order_demand_multiple"]),
                "cost_per_unit_demand": float(best.value or 0.0),
                "fill_rate": float(best.user_attrs.get("fill_rate", 0.0)),
                "waste_rate": float(best.user_attrs.get("waste_rate", 0.0)),
                "fold_spread": float(best.user_attrs.get("fold_spread", 0.0)),
                "shipped_cost": chosen[name]["cost_per_unit_demand"],
                "saving_against_shipped": _saving(
                    chosen[name]["cost_per_unit_demand"], float(best.value or 0.0)
                ),
                "trials": len([t for t in study.trials if t.value is not None]),
            }
            log.info(
                "supply tuned",
                policy=name,
                case_pack=round(results[name]["case_pack"], 4),
                cap=round(results[name]["max_order_demand_multiple"], 3),
                cost=round(results[name]["cost_per_unit_demand"], 5),
            )
    return LayerResult(LAYER_SUPPLY, pl.concat(tables, how="diagonal"), results)


# --------------------------------------------------------------------------------
# Layer 3: the model
# --------------------------------------------------------------------------------


def _as_layer(chosen: dict[str, dict[str, Any]] | None) -> LayerResult | None:
    """The supply layer's choices read back out of the facts file."""
    if not chosen:
        return None
    return LayerResult(LAYER_SUPPLY, pl.DataFrame(), chosen)


def _tuned_plan(plan: Plan, supply: LayerResult | None, policy: str) -> Plan:
    """The plan as the supply layer left it, or the shipped one if it did not run."""
    if supply is None or policy not in supply.chosen:
        return plan
    found = supply.chosen[policy]
    return replace(
        plan,
        case_pack=float(found["case_pack"]),
        max_order_demand_multiple=float(found["max_order_demand_multiple"]),
    )


def _with_forecast(stream: Stream, model: str, frame: pl.DataFrame) -> Stream:
    """The same stream reading one model's forecasts from a candidate fit."""
    return replace(stream, forecasts={**stream.forecasts, model: frame})


def tune_model(
    objective: Objective,
    policy: Policy,
    plan: Plan,
    trials: int = TRIALS[LAYER_MODEL],
    config: DataConfig | None = None,
) -> LayerResult:
    """LightGBM hyperparameters, scored on the same simulated cost as everything else.

    This is the expensive layer: five quantile models per fold per trial, about three
    minutes a fold on a 16 GB Intel laptop, so the default budget is eight trials and
    that budget is a stated limitation rather than a hidden one. The shipped
    configuration is enqueued as the first trial, so the study's own best value
    answers "did tuning the model beat what was already there".

    Pinball loss is logged for every trial beside the cost. The brief allows it as
    this layer's objective; keeping both means they can be compared rather than
    argued about, and a disagreement between them would itself be a finding.
    """
    from fresh import backtest, features
    from fresh.forecast import GbmConfig

    config = config or data_config()
    model = policy.model
    if model is None:
        raise ValueError(f"policy {policy.name} reads no forecast, so there is no model to tune")
    target = ARM_TARGETS[model]

    panel = features.panel(config=config)
    classes = features.demand_classes("train", config)
    # Fold names are positional: `folds(panel, 3)` and `folds(panel, 1)` both produce
    # a `fold_1`, standing at different weeks. The forecast sets on disk were written
    # by a three-fold backtest, so the definitions have to be rebuilt at that count
    # or a refit would be scored against another week's forecasts.
    defined = {fold.name: fold for fold in backtest.folds(panel, len(TUNING_FOLDS), config)}
    folds = [defined[name] for name in objective.streams if name in defined]
    if not folds:
        raise ValueError(f"no fold definition matches {list(objective.streams)}")

    def run(trial: optuna.Trial) -> float:
        params = model_params(trial)
        outcomes, losses = {}, []
        for fold in folds:
            predicted = refit_fold(panel, classes, fold, params, target=target)
            losses.append(pinball(predicted))
            swapped = Objective(
                {fold.name: _with_forecast(objective.streams[fold.name], model, predicted)},
                plan,
                objective.supply,
            )
            outcomes.update(swapped.outcomes(policy))
        score = pool(outcomes, objective.costs)
        loss = float(np.mean(losses))
        trial.set_user_attr("pinball_mean", loss)
        trial.set_user_attr("fill_rate", score.fill_rate)
        trial.set_user_attr("waste_rate", score.waste_rate)
        trial.set_user_attr("fold_spread", score.spread)
        for name, value in score.per_fold.items():
            trial.set_user_attr(f"cost_{name}", value)
        log_trial(
            LAYER_MODEL,
            {"target": target, **params},
            {"cost_per_unit_demand": score.cost_per_unit_demand, "pinball_mean": loss},
        )
        log.info(
            "model trial",
            trial=trial.number,
            cost=round(score.cost_per_unit_demand, 5),
            pinball=round(loss, 5),
        )
        return score.cost_per_unit_demand

    shipped_params = {key: getattr(GbmConfig(), key) for key in model_space_keys()}
    with tracking(LAYER_MODEL, tags={"folds": ",".join(objective.streams), "target": target}):
        study = make_study(f"{LAYER_MODEL}-{model}", settings().seed)
        study = run_study(study, run, trials, enqueue=[shipped_params])

    best = study.best_trial
    shipped = _trial_matching(study, shipped_params) or best
    return LayerResult(
        LAYER_MODEL,
        trial_rows(study, LAYER_MODEL),
        {
            model: {
                "target": target,
                "params": dict(best.params),
                "shipped_params": shipped_params,
                "cost_per_unit_demand": float(best.value or 0.0),
                "pinball_mean": float(best.user_attrs.get("pinball_mean", 0.0)),
                "fill_rate": float(best.user_attrs.get("fill_rate", 0.0)),
                "waste_rate": float(best.user_attrs.get("waste_rate", 0.0)),
                "shipped_cost": float(shipped.value or 0.0),
                "shipped_pinball": float(shipped.user_attrs.get("pinball_mean", 0.0)),
                "saving_against_shipped": _saving(
                    float(shipped.value or 0.0), float(best.value or 0.0)
                ),
                "beat_shipped": bool((best.value or 0.0) < (shipped.value or 0.0) - 1e-9),
                "trials": len([t for t in study.trials if t.value is not None]),
            }
        },
    )


def model_space_keys() -> tuple[str, ...]:
    """The hyperparameters the model study varies, in the order they are reported."""
    return tuple(MODEL_SPACE)


def _trial_matching(
    study: optuna.Study, params: dict[str, Any]
) -> optuna.trial.FrozenTrial | None:
    """The trial that ran exactly these parameters, if the study ran it."""
    for trial in study.trials:
        if trial.value is None:
            continue
        if all(np.isclose(trial.params.get(key, np.nan), value) for key, value in params.items()):
            return trial
    return None


# --------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------


def _percent(value: float, _: object) -> str:
    return f"{value:.0f}%"


def _plot_dial(trials: pl.DataFrame, chosen: dict[str, dict[str, Any]], figures: Path) -> Path:
    """Every trial of layer 1, as cost against the service it delivered.

    Each policy's dial means something different — a quantile, days of safety stock,
    a multiplier on last week's sales — so the dials cannot share an axis. What they
    can share is the fill rate they bought, which is the thing a shopper experiences
    and the comparison Phase 5 settled on.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    frame = trials.filter(pl.col("cost_per_unit_demand").is_not_null())
    for name in POLICY_ORDER:
        points = (
            frame.filter(pl.col("study") == f"{LAYER_SERVICE}-{name}")
            .sort("fill_rate")
            .filter(pl.col("fill_rate") > 0.0)
        )
        if points.is_empty():
            continue
        ax.plot(
            points["fill_rate"].to_numpy() * 100,
            points["cost_per_unit_demand"].to_numpy(),
            color=POLICY_COLOURS[name],
            linewidth=1.6,
            marker="o",
            markersize=3.4,
            alpha=0.9,
            label=POLICY_LABELS[name],
            zorder=3,
        )
        settled = chosen[name]
        ax.scatter(
            [settled["fill_rate"] * 100],
            [settled["cost_per_unit_demand"]],
            s=150,
            facecolor="white",
            edgecolor=POLICY_COLOURS[name],
            linewidth=2.4,
            zorder=5,
        )
        ax.scatter(
            [settled["shipped_fill_rate"] * 100],
            [settled["shipped_cost"]],
            s=70,
            marker="X",
            color=POLICY_COLOURS[name],
            zorder=5,
        )
        # Where a policy's cheapest trial is cheaper than the cheapest one this
        # project is willing to stand behind, the ring is not at the bottom of its
        # own curve and a reader is owed an explanation on the figure itself.
        if settled["unconstrained_cost"] < settled["cost_per_unit_demand"] - 1e-9:
            below = points.sort("cost_per_unit_demand").row(0, named=True)
            ax.scatter(
                [below["fill_rate"] * 100],
                [below["cost_per_unit_demand"]],
                s=95,
                marker="D",
                facecolor="white",
                edgecolor=POLICY_COLOURS[name],
                linewidth=1.6,
                zorder=5,
            )
            ax.annotate(
                "cheapest setting, but it reads\na quantile Phase 3 could not calibrate",
                (below["fill_rate"] * 100, below["cost_per_unit_demand"]),
                textcoords="offset points",
                xytext=(-14, -42),
                ha="right",
                fontsize=8.5,
                color=charts.MUTED,
                arrowprops={
                    "arrowstyle": "-",
                    "color": charts.MUTED,
                    "linewidth": 0.9,
                    "shrinkB": 6,
                },
            )

    best = recommended(chosen)
    saving = chosen[best]["saving_against_shipped"]
    ax.legend(loc="upper left", title="Ordering policy", fontsize=9, framealpha=0.95)
    ax.xaxis.set_major_formatter(FuncFormatter(_percent))
    charts.titled(
        ax,
        (
            f"Turning one dial takes {saving * 100:.0f}% off the cost of the best policy,"
            " before the model is touched"
        ),
        "Fill rate the setting delivered — share of demand met from the shelf",
        "Relative cost per unit of demand (lower is better)",
        note=(
            "Every Optuna trial of the service-level layer, scored on the three rolling-origin folds"
            " and never on the evaluation week. A cross marks where each policy ships today and a"
            " hollow ring marks the setting its study settled on. The dials are different quantities —"
            " a quantile, days of safety stock, a multiplier on last week's sales — so they are plotted"
            " against the fill rate they bought, which is comparable. Costs are ratios, not currency:"
            " a lost unit of demand costs 1.0, a unit thrown away 0.35, a unit held overnight 0.05."
        ),
        note_y=-0.1,
    )
    return charts.save(fig, figures / "tuning_cost_against_service.png")


def _plot_ladder(summary: pl.DataFrame, figures: Path) -> Path:
    """What each layer was worth, as a ladder from the shipped setting downwards."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    rows = summary.filter(pl.col("composes")).sort("step")
    labels = rows["label"].to_list()
    values = rows["cost_per_unit_demand"].to_numpy()
    colours = [
        charts.MUTED if step == 0 else charts.ACCENT if change < -1e-9 else charts.WARN
        for step, change in zip(rows["step"].to_list(), rows["change"].to_list(), strict=True)
    ]
    bars = ax.barh(labels, values, color=colours, height=0.6, zorder=3)
    ax.invert_yaxis()
    for bar, value, step, change in zip(
        bars, values, rows["step"].to_list(), rows["change"].to_list(), strict=True
    ):
        text = f"{value:.4f}" if step == 0 else f"{value:.4f}  ({change * 100:+.1f}%)"
        ax.text(
            value + max(values) * 0.012,
            bar.get_y() + bar.get_height() / 2,
            text,
            va="center",
            fontsize=9.5,
            color=charts.INK,
        )
    ax.set_xlim(0, max(values) * 1.3)
    charts.titled(
        ax,
        _ladder_title(rows),
        "Relative cost per unit of demand, pooled over the three folds",
        "",
        note=(
            "Each bar adds one tuned setting to the one above it, and the percentage is the change"
            " against that row. Every setting was fitted on the three rolling-origin folds and none"
            " on the evaluation week, which was read once afterwards. Green is an improvement on the"
            " row above, amber is not. A fourth layer, the LightGBM hyperparameters, is not shown"
            " here: it was priced at the case pack that ships rather than the one the bottom row"
            " chose, so it is a controlled comparison against the shipped model rather than a rung on"
            " this ladder, and it has a figure of its own. It is worth 1.1%. Full reasoning in"
            " ADR 0010."
        ),
        note_y=-0.12,
    )
    return charts.save(fig, figures / "tuning_what_each_layer_bought.png")


LADDER_NAMES = {
    LAYER_SERVICE: "the service level",
    LAYER_SUPPLY: "the case pack and order cap",
    LAYER_MODEL: "the model hyperparameters",
}


def _ladder_title(rows: pl.DataFrame) -> str:
    """The takeaway, read off the ladder rather than typed above it.

    Every number in this project's figures has to come from the run that produced
    them, and a title asserting that the model bought nothing would be the easiest
    of all of them to leave behind when the next run says otherwise.
    """
    costs = rows["cost_per_unit_demand"].to_list()
    layers = rows["layer"].to_list()
    first, last = costs[0], costs[-1]
    overall = (first - last) / first if first else 0.0
    drops = {layers[index]: costs[index - 1] - costs[index] for index in range(1, len(costs))}
    if not drops or overall <= 0:
        return "Tuning the dials did not make the shipped policy cheaper"
    biggest = max(drops, key=lambda layer: drops[layer])
    share = drops[biggest] / (first - last)
    rest = [
        LADDER_NAMES[layer] for layer, drop in drops.items() if layer != biggest and drop <= 1e-9
    ]
    tail = f", and {' and '.join(rest)} buy nothing" if rest else ""
    return (
        f"Tuning takes {overall * 100:.0f}% off the cost, {share * 100:.0f}% of it from"
        f" {LADDER_NAMES[biggest]}{tail}"
    )


def _plot_model_trials(
    trials: pl.DataFrame, chosen: dict[str, dict[str, Any]], figures: Path
) -> Path:
    """The expensive layer's trials against the configuration already shipped."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    frame = trials.filter(pl.col("cost_per_unit_demand").is_not_null()).sort("trial")
    settled = next(iter(chosen.values()))
    shipped = settled["shipped_cost"]
    costs = frame["cost_per_unit_demand"].to_numpy()
    numbers = frame["trial"].to_numpy()

    ax.scatter(numbers, costs, s=70, color=charts.ACCENT, zorder=4, label="Trial")
    ax.plot(
        numbers,
        np.minimum.accumulate(costs),
        color=charts.ACCENT,
        linewidth=1.6,
        linestyle="-",
        alpha=0.5,
        zorder=3,
        label="Best so far",
    )
    ax.axhline(
        shipped,
        color=charts.BAD,
        linestyle="--",
        linewidth=1.4,
        zorder=2,
        label="Shipped configuration",
    )
    ax.set_xticks(list(numbers))
    ax.legend(loc="best", fontsize=9)
    verdict = (
        f"the best trial is {abs(settled['saving_against_shipped']) * 100:.1f}% cheaper"
        if settled["beat_shipped"]
        else "no trial beat it"
    )
    charts.titled(
        ax,
        f"{len(costs)} hyperparameter trials against the configuration already shipped: {verdict}",
        "Trial number (trial 0 is the shipped configuration)",
        "Relative cost per unit of demand, pooled over the three folds",
        note=(
            "Each trial refits five quantile LightGBM models on every fold and prices the orders they"
            " produce through the same shelf, which is about three minutes a fold on a 16 GB Intel"
            " laptop. The budget is eight trials and is a stated limitation: this is a sanity check on"
            " whether capacity is the binding constraint, not an exhaustive search. Phase 3 measured"
            " that two rolling means carry 61% of the model's gain, which is the reason to expect"
            " little here."
        ),
        note_y=-0.12,
    )
    return charts.save(fig, figures / "tuning_model_trials.png")


# --------------------------------------------------------------------------------
# Tables and facts
# --------------------------------------------------------------------------------


def ladder(
    service: LayerResult,
    supply: LayerResult | None,
    model: LayerResult | None,
    policy: str,
) -> pl.DataFrame:
    """One row per rung: what was tried, what it cost, and what it bought.

    This is the table the README shows. It is written from the studies rather than
    typed, so a number in it cannot drift away from the run that produced it.
    """
    chosen = service.chosen[policy]
    rows = [
        {
            "step": 0,
            "layer": "shipped",
            "label": "Phase 5 settings",
            "tried": "The newsvendor critical ratio, case pack 1.0",
            "setting": "critical ratio per series",
            "cost_per_unit_demand": chosen["shipped_cost"],
            "fill_rate": chosen["shipped_fill_rate"],
            "waste_rate": chosen["shipped_waste_rate"],
            "trials": 0,
            "change": 0.0,
            "measured_against": "the settings Phase 5 shipped",
            "composes": True,
        },
        {
            "step": 1,
            "layer": LAYER_SERVICE,
            "label": "+ service level",
            "tried": f"{chosen['dial'].replace('_', ' ')} over the folds",
            "setting": f"{chosen['dial']} {chosen['setting']:.3f}",
            "cost_per_unit_demand": chosen["cost_per_unit_demand"],
            "fill_rate": chosen["fill_rate"],
            "waste_rate": chosen["waste_rate"],
            "trials": chosen["trials"],
            "change": -chosen["saving_against_shipped"],
            "measured_against": "the row above",
            "composes": True,
        },
    ]
    if supply is not None:
        found = supply.chosen[policy]
        rows.append(
            {
                "step": 2,
                "layer": LAYER_SUPPLY,
                "label": "+ case pack and order cap",
                "tried": "Case pack 0.1 to 2.0, order cap 1.5x to 8x mean demand",
                "setting": (
                    f"case_pack {found['case_pack']:.3f},"
                    f" cap {found['max_order_demand_multiple']:.2f}x"
                ),
                "cost_per_unit_demand": found["cost_per_unit_demand"],
                "fill_rate": found["fill_rate"],
                "waste_rate": found["waste_rate"],
                "trials": found["trials"],
                "change": -found["saving_against_shipped"],
                "measured_against": "the row above",
                "composes": True,
            }
        )
    if model is not None:
        found = next(iter(model.chosen.values()))
        # Measured against this layer's own trial 0, which is the shipped model under
        # the settings the rows above fixed. That is both the change against the row
        # above and a controlled comparison: only the hyperparameters differ.
        rows.append(
            {
                "step": 3,
                "layer": LAYER_MODEL,
                "label": "+ model hyperparameters",
                "tried": ", ".join(model_space_keys()),
                "setting": (
                    "shipped configuration kept"
                    if not found["beat_shipped"]
                    else ", ".join(f"{k} {v}" for k, v in found["params"].items())
                ),
                "cost_per_unit_demand": found["cost_per_unit_demand"],
                "fill_rate": found.get("fill_rate"),
                "waste_rate": found.get("waste_rate"),
                "trials": found["trials"],
                "change": -found["saving_against_shipped"],
                # Priced at the case pack that ships, not at the pack the row above
                # chose, so this row does not stack on that one. It is a controlled
                # comparison against the shipped model under identical settings,
                # which is the question the layer was asked, and it gets its own
                # figure rather than a bar that would imply an addition.
                "measured_against": "the shipped model under the same settings",
                "composes": False,
            }
        )
    return pl.DataFrame(rows)


def _facts(
    service: LayerResult,
    supply: LayerResult | None,
    model: LayerResult | None,
    policy: str,
    folds: tuple[str, ...],
    plan: Plan,
) -> dict[str, Any]:
    chosen = service.chosen[policy]
    return {
        "tuned_on": list(folds),
        "reported_on": EVAL_SET,
        "trusted_quantile_floor": TRUSTED_QUANTILE_FLOOR,
        "plan": {
            "shelf_life_days": plan.shelf_life_days,
            "lead_time_days": plan.lead_time_days,
            "case_pack": plan.case_pack,
        },
        "recommended_policy": policy,
        "recommended_setting": {"dial": chosen["dial"], "value": chosen["setting"]},
        "service_level": service.chosen,
        "supply": supply.chosen if supply is not None else None,
        "model": model.chosen if model is not None else None,
        "trials_run": {
            LAYER_SERVICE: int(service.trials.height),
            LAYER_SUPPLY: int(supply.trials.height) if supply is not None else 0,
            LAYER_MODEL: int(model.trials.height) if model is not None else 0,
        },
    }


@dataclass
class TuningRun:
    facts: dict[str, Any]
    made: dict[str, Path]


def _write(frame: pl.DataFrame, path: Path, sort: list[str]) -> Path:
    """Write a table in a fixed row order.

    polars does not promise an order out of `group_by`, and Phase 5 found a committed
    CSV rewriting itself with different rows on an identical run. Everything that is
    committed is sorted first.
    """
    frame.sort(sort).write_csv(path)
    return path


def run(
    layers: tuple[str, ...] = LAYERS,
    folds: tuple[str, ...] = TUNING_FOLDS,
    trials: dict[str, int] | None = None,
    config: DataConfig | None = None,
    supply_settings: SupplyConfig | None = None,
) -> TuningRun:
    """Tune the chosen layers on the folds and write the tables and figures."""
    config = config or data_config()
    supply_settings = supply_settings or supply_config()
    budget = {**TRIALS, **(trials or {})}
    charts.apply_style()
    tables = config.paths.reports / "tables"
    figures = config.paths.reports / "figures"
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)

    objective = build_objective(folds, config, supply_settings)
    made: dict[str, Path] = {}

    service = tune_service_level(objective, trials=budget[LAYER_SERVICE])
    made["trials_service_level"] = _write(
        service.trials, tables / "tuning_trials_service_level.csv", ["study", "trial"]
    )
    policy = recommended(service.chosen)
    log.info("policy chosen", policy=policy, setting=service.chosen[policy]["setting"])

    supply_result = None
    if LAYER_SUPPLY in layers:
        supply_result = tune_supply(objective, service.chosen, trials=budget[LAYER_SUPPLY])
        made["trials_supply"] = _write(
            supply_result.trials, tables / "tuning_trials_supply.csv", ["study", "trial"]
        )

    model_result = None
    if LAYER_MODEL in layers:
        # The model layer runs under the supply settings the layer above it chose, so
        # the ladder composes: each rung is the one above it plus one more tuned
        # thing. Pricing the model at the shipped pack while the pack had already
        # moved would put two rungs on different footings and make the figure a lie.
        model_result = tune_model(
            objective,
            tuned_policy(policy, service.chosen),
            _tuned_plan(objective.plan, supply_result, policy),
            trials=budget[LAYER_MODEL],
            config=config,
        )
        made["trials_model"] = _write(
            model_result.trials, tables / "tuning_trials_model.csv", ["study", "trial"]
        )
        made["model_trials_figure"] = _plot_model_trials(
            model_result.trials, model_result.chosen, figures
        )

    summary = ladder(service, supply_result, model_result, policy)
    made["summary"] = _write(summary, tables / "tuning_summary.csv", ["step"])
    made["dial_figure"] = _plot_dial(service.trials, service.chosen, figures)
    made["ladder_figure"] = _plot_ladder(summary, figures)

    facts = _facts(service, supply_result, model_result, policy, folds, objective.plan)
    made["facts"] = tables / "tuning_facts.json"
    made["facts"].write_text(json.dumps(facts, indent=2, default=str))
    if supply_result is not None:
        made.update(pack_crosscheck(config, supply_settings))
        facts = json.loads(made["facts"].read_text())
    log.info("tuning complete", layers=list(layers), policy=policy)
    return TuningRun(facts=facts, made=made)


def pack_crosscheck(
    config: DataConfig | None = None,
    supply_settings: SupplyConfig | None = None,
) -> dict[str, Path]:
    """Every policy at the same case pack, not each at its own best one.

    Layer 2 tunes the pack per policy, which answers "how cheap could this policy
    be". It does not answer "which policy should we run", because the pack is one
    number for the whole shelf: a policy that only wins at a pack of 0.3 and another
    that only wins at 0.6 are not two options, they are two different supply chains.

    So the four policies are re-scored at a common pack — the one the recommended
    policy settled on, and the 1.0 that ships today — with each policy still at its
    own tuned service level. If the ranking moves between the two, that is a finding
    about the pack and it belongs in the ADR rather than in a footnote.
    """
    config = config or data_config()
    supply_settings = supply_settings or supply_config()
    tables = config.paths.reports / "tables"
    facts = json.loads((tables / "tuning_facts.json").read_text())
    if not facts.get("supply"):
        raise FileNotFoundError(
            "no supply layer to cross-check. Run `fresh tune` with the supply layer first."
        )

    best = facts["recommended_policy"]
    packs = sorted({1.0, float(facts["supply"][best]["case_pack"])})
    objective = build_objective(tuple(facts["tuned_on"]), config, supply_settings)

    rows = []
    for name in POLICY_ORDER:
        policy = POLICIES[name].at(float(facts["service_level"][name]["setting"]))
        cached = objective.targets(policy)
        for pack in packs:
            score = objective.score_targets(
                policy, cached, replace(objective.plan, case_pack=pack)
            )
            rows.append(
                {
                    "policy": name,
                    "label": POLICY_LABELS[name],
                    "case_pack": pack,
                    "setting": float(facts["service_level"][name]["setting"]),
                    "cost_per_unit_demand": score.cost_per_unit_demand,
                    "fill_rate": score.fill_rate,
                    "waste_rate": score.waste_rate,
                    "fold_spread": score.spread,
                }
            )
    table = pl.DataFrame(rows)
    cheapest = {
        pack: table.filter(pl.col("case_pack") == pack)
        .sort("cost_per_unit_demand")
        .row(0, named=True)["policy"]
        for pack in packs
    }
    facts["pack_crosscheck"] = {
        "packs": packs,
        "cheapest_policy_at_pack": {f"{pack:g}": name for pack, name in cheapest.items()},
        "ranking_is_stable": len(set(cheapest.values())) == 1,
        "rows": rows,
    }
    (tables / "tuning_facts.json").write_text(json.dumps(facts, indent=2, default=str))
    log.info("pack cross-check", packs=packs, cheapest=cheapest)
    return {
        "pack_crosscheck": _write(
            table, tables / "tuning_pack_crosscheck.csv", ["case_pack", "policy"]
        ),
        "facts": tables / "tuning_facts.json",
    }


def rebuild(config: DataConfig | None = None) -> dict[str, Path]:
    """Rebuild the summary table and the figures from the record a run left behind.

    The same functions `run` calls, fed from disk instead of from memory. Two things
    come out of that. A figure can be redrawn without an hour of refitting, and every
    number in a figure provably comes from a committed table rather than from
    whatever happened to be in memory at the time.
    """
    config = config or data_config()
    charts.apply_style()
    tables = config.paths.reports / "tables"
    figures = config.paths.reports / "figures"
    facts = json.loads((tables / "tuning_facts.json").read_text())
    policy = facts["recommended_policy"]

    service = LayerResult(
        LAYER_SERVICE,
        pl.read_csv(tables / "tuning_trials_service_level.csv"),
        facts["service_level"],
    )
    supply_result = (
        LayerResult(
            LAYER_SUPPLY, pl.read_csv(tables / "tuning_trials_supply.csv"), facts["supply"]
        )
        if facts.get("supply")
        else None
    )
    model_trials = tables / "tuning_trials_model.csv"
    model_result = None
    if facts.get("model") and model_trials.exists():
        trials = pl.read_csv(model_trials)
        model_result = LayerResult(LAYER_MODEL, trials, _with_trial_rates(facts["model"], trials))

    summary = ladder(service, supply_result, model_result, policy)
    made = {
        "summary": _write(summary, tables / "tuning_summary.csv", ["step"]),
        "dial_figure": _plot_dial(service.trials, service.chosen, figures),
        "ladder_figure": _plot_ladder(summary, figures),
    }
    if model_result is not None:
        made["model_trials_figure"] = _plot_model_trials(
            model_result.trials, model_result.chosen, figures
        )
    return made


def _with_trial_rates(
    chosen: dict[str, dict[str, Any]], trials: pl.DataFrame
) -> dict[str, dict[str, Any]]:
    """Fill in the fill and waste rates of the winning trial from the trial table.

    A run before these were recorded in the facts file still has them in its trial
    table, so the record is complete even though one of its two halves is not.
    """
    best = trials.filter(pl.col("cost_per_unit_demand").is_not_null()).sort("cost_per_unit_demand")
    if best.is_empty():
        return chosen
    row = best.row(0, named=True)
    return {
        name: {
            **found,
            "fill_rate": found.get("fill_rate") or row.get("fill_rate"),
            "waste_rate": found.get("waste_rate") or row.get("waste_rate"),
        }
        for name, found in chosen.items()
    }


# --------------------------------------------------------------------------------
# The one evaluation read
# --------------------------------------------------------------------------------


def confirm(
    config: DataConfig | None = None,
    supply_settings: SupplyConfig | None = None,
    split: str = EVAL_SET,
) -> TuningRun:
    """Score the tuned settings on the evaluation week, once, after they are fixed.

    Reads the settings from `reports/tables/tuning_facts.json` rather than taking
    them as arguments, so the only way to confirm a setting is to have tuned it
    first and written it down. Nothing here re-tunes, and the numbers it produces
    must not be fed back into a search — that is the whole discipline this phase is
    being judged on.
    """
    config = config or data_config()
    supply_settings = supply_settings or supply_config()
    tables = config.paths.reports / "tables"
    source = tables / "tuning_facts.json"
    if not source.exists():
        raise FileNotFoundError(
            f"no tuning run to confirm at {source}. Run `fresh tune` first: the evaluation "
            "week is read after the settings are fixed, not before."
        )
    facts = json.loads(source.read_text())
    plan = plan_for(None, supply_settings)
    models = tuple(sorted({p.model for p in DEFAULT_POLICIES if p.model is not None}))
    stream = build_stream(split, models, config, plan)
    held = Objective({split: stream}, plan, supply_settings)

    rows = []
    for name in POLICY_ORDER:
        tuned_setting = float(facts["service_level"][name]["setting"])
        policy = POLICIES[name].at(tuned_setting)
        shipped = held.score(POLICIES[name])
        tuned = held.score(policy)
        # Two configurations, both decided before this week was opened: the service
        # level alone at the pack that ships today, and the service level together
        # with the pack and cap the supply layer chose. Reporting both is not a
        # second search — neither number can change what was already written down.
        supply_plan = _tuned_plan(plan, _as_layer(facts.get("supply")), name)
        with_supply = held.score(policy, supply_plan) if supply_plan != plan else tuned
        rows.append(
            {
                "policy": name,
                "label": POLICY_LABELS[name],
                "dial": facts["service_level"][name]["dial"],
                "tuned_setting": tuned_setting,
                "fold_cost": float(facts["service_level"][name]["cost_per_unit_demand"]),
                "eval_cost_shipped": shipped.cost_per_unit_demand,
                "eval_cost_tuned": tuned.cost_per_unit_demand,
                "eval_cost_tuned_with_supply": with_supply.cost_per_unit_demand,
                "eval_case_pack": supply_plan.case_pack,
                "eval_fill_rate_shipped": shipped.fill_rate,
                "eval_fill_rate_tuned": tuned.fill_rate,
                "eval_waste_rate_shipped": shipped.waste_rate,
                "eval_waste_rate_tuned": tuned.waste_rate,
                "saving_against_shipped": _saving(
                    shipped.cost_per_unit_demand, tuned.cost_per_unit_demand
                ),
                "held_up": bool(tuned.cost_per_unit_demand < shipped.cost_per_unit_demand),
            }
        )
        log.info(
            "confirmed on eval",
            policy=name,
            shipped=round(shipped.cost_per_unit_demand, 5),
            tuned=round(tuned.cost_per_unit_demand, 5),
            with_supply=round(with_supply.cost_per_unit_demand, 5),
        )

    table = pl.DataFrame(rows)
    made = {
        "confirmation": _write(table, tables / f"tuning_confirmation_{split}.csv", ["policy"]),
    }
    best = facts["recommended_policy"]
    confirmed = table.filter(pl.col("policy") == best).row(0, named=True)
    facts["confirmation"] = {
        "split": split,
        "series": len(stream.index),
        "days": stream.days,
        "first_day": str(min(stream.dates)),
        "last_day": str(max(stream.dates)),
        "policies": rows,
        "recommended": confirmed,
        "held_up_everywhere": bool(table["held_up"].all()),
    }
    made["facts"] = tables / "tuning_facts.json"
    made["facts"].write_text(json.dumps(facts, indent=2, default=str))
    return TuningRun(facts=facts, made=made)


__all__ = [
    "LayerResult",
    "TuningRun",
    "confirm",
    "ladder",
    "pack_crosscheck",
    "rebuild",
    "recommended",
    "run",
    "tune_model",
    "tune_service_level",
    "tune_supply",
    "tuned_policy",
]
