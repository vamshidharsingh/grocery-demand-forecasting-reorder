"""The `fresh` command line. Every pipeline step is reachable from here."""

from __future__ import annotations

import re
from typing import Annotated

import typer

from fresh import logs
from fresh.config import data_config

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Censored-demand recovery, forecasting and reordering for fresh grocery retail.",
)
data_app = typer.Typer(no_args_is_help=True, help="Pull, prepare and validate the dataset.")
app.add_typer(data_app, name="data")

SplitOption = Annotated[str, typer.Option("--split", help="train, eval, or all.")]
ForecastSetOption = Annotated[
    str, typer.Option("--split", help="eval, or a rolling-origin fold such as fold_1.")
]

# A rolling-origin fold is a forecast set rather than a data split: its week sits
# inside the training split. Phase 6 tunes on the folds, so anything that reads a
# forecast set has to be able to name one.
FOLD_PATTERN = re.compile(r"^fold_\d+$")


def _splits(split: str) -> tuple[str, ...]:
    known = tuple(data_config().source.files)
    if split == "all":
        return known
    if split not in known:
        raise typer.BadParameter(f"unknown split {split!r}; expected one of {known} or 'all'")
    return (split,)


def _forecast_sets(split: str) -> tuple[str, ...]:
    """Split names and fold names both address a forecast set on disk."""
    if FOLD_PATTERN.match(split):
        return (split,)
    return _splits(split)


@data_app.command("pull")
def data_pull(
    split: SplitOption = "all",
    force: Annotated[
        bool, typer.Option("--force", help="Download again even if the file is present.")
    ] = False,
    record_checksums: Annotated[
        bool,
        typer.Option(
            "--record-checksums", help="Write the observed SHA256 into configs/data.yaml."
        ),
    ] = False,
) -> None:
    """Download the raw parquet files and check them against the recorded checksums."""
    from fresh.data import pull

    pull(splits=_splits(split), force=force, record_checksums=record_checksums)


@data_app.command("prepare")
def data_prepare(split: SplitOption = "all") -> None:
    """Convert the raw files into the curated daily table, one parquet per city."""
    from fresh.prepare import build, build_all, series_index

    if split == "all":
        build_all()
        return
    index = series_index()
    for name in _splits(split):
        build(name, index=index)


@data_app.command("validate")
def data_validate(
    split: SplitOption = "all",
    strict: Annotated[
        bool, typer.Option("--strict/--no-strict", help="Exit non-zero when a fatal check fails.")
    ] = True,
) -> None:
    """Run the data contract and write the validation report."""
    from fresh.schema import validate, write_report

    reports = [validate(name, strict=False) for name in _splits(split)]
    path = write_report(reports)
    typer.echo(f"validation report: {path}")
    broken = [c.name for r in reports for c in r.fatal_failures]
    if broken:
        typer.secho(f"data contract broken: {', '.join(broken)}", fg=typer.colors.RED, err=True)
        if strict:
            raise typer.Exit(code=1)


@app.command("eda")
def eda(split: SplitOption = "train") -> None:
    """Write the exploration figures and tables used by the README."""
    from fresh.eda import run

    for name in _splits(split):
        made = run(name)
        for key, path in made.items():
            typer.echo(f"{key}: {path}")


@app.command("classify")
def classify_cmd(
    split: SplitOption = "train",
    value: Annotated[str, typer.Option("--value", help="Column to classify on.")] = "sale_amount",
) -> None:
    """Classify every series as smooth, erratic, intermittent or lumpy."""
    from fresh.classify import classify, write
    from fresh.prepare import scan

    for name in _splits(split):
        table = classify(scan(name), value=value)
        write(table, f"{value}_{name}")


@app.command("recover")
def recover_cmd(
    split: SplitOption = "train",
    method: Annotated[
        str | None,
        typer.Option(
            "--method",
            help="profile or tobit. Left out, the masking test picks one.",
        ),
    ] = None,
    masking_test: Annotated[
        bool,
        typer.Option(
            "--masking-test/--no-masking-test",
            help="Score both recoverers against masked clean days before applying one.",
        ),
    ] = True,
) -> None:
    """Recover the demand stockouts hid, and write the figures that justify the method."""
    from fresh.recover import METHODS
    from fresh.recover_report import run

    if method is not None and method not in METHODS:
        raise typer.BadParameter(f"unknown method {method!r}; expected one of {METHODS}")
    chosen = method
    for name in _splits(split):
        result = run(name, method=chosen, run_masking_test=masking_test and chosen is None)
        # The masking test is scored on the training split, so running it again for
        # every other split would redo a minute of work to reach the same answer.
        chosen = result.method
        typer.echo(f"{name}: method {result.method}")
        for key, path in result.made.items():
            typer.echo(f"{key}: {path}")


FoldsOption = Annotated[int, typer.Option("--folds", help="Rolling-origin folds to score.")]
SlowOption = Annotated[
    bool,
    typer.Option(
        "--slow-models/--no-slow-models",
        help="Include ETS and TSB, which fit one model per series.",
    ),
]


@app.command("backtest")
def backtest_cmd(folds: FoldsOption = 3, slow_models: SlowOption = True) -> None:
    """Score every forecaster on rolling origins inside the training split."""
    from fresh.forecast_report import run_backtest

    result = run_backtest(folds=folds, with_slow_models=slow_models)
    for key, path in result.items():
        typer.echo(f"{key}: {path}")


@app.command("train")
def train_cmd(slow_models: SlowOption = True) -> None:
    """Fit on the full training split and score the 7-day evaluation week, once."""
    from fresh.forecast_report import run_final

    result = run_final(with_slow_models=slow_models)
    for key, path in result.items():
        typer.echo(f"{key}: {path}")


@app.command("reconcile")
def reconcile_cmd() -> None:
    """Measure hierarchical reconciliation against leaving the forecasts alone."""
    from fresh.config import data_config
    from fresh.reconcile import experiment

    config = data_config()
    scored = experiment(config)
    out = config.paths.reports / "tables" / "reconciliation_check.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    scored.write_csv(out)
    typer.echo(f"reconciliation check: {out}")


@app.command("reorder")
def reorder_cmd(
    split: ForecastSetOption = "eval",
    model: Annotated[
        str,
        typer.Option(
            "--model", help="Forecast set to order from, as named in data/parquet/forecasts."
        ),
    ] = "lgbm_recovered_conformal",
    series: Annotated[
        int | None,
        typer.Option("--series", help="Explain one store-product's order instead of running all."),
    ] = None,
) -> None:
    """Turn forecast quantiles into order quantities, and explain them."""
    from fresh.reorder_report import recommendation_for, run

    if series is not None:
        rec = recommendation_for(series, split=split, model=model)
        typer.echo(rec.sentence())
        return
    for name in _forecast_sets(split):
        result = run(name, model=model)
        for key, path in result.made.items():
            typer.echo(f"{key}: {path}")


@app.command("simulate")
def simulate_cmd(split: ForecastSetOption = "eval") -> None:
    """Run four ordering policies through the same shelf and price the difference."""
    from fresh.simulate_report import run

    for name in _forecast_sets(split):
        result = run(name)
        for key, path in result.made.items():
            typer.echo(f"{key}: {path}")


@app.command("tune")
def tune_cmd(
    layer: Annotated[
        str,
        typer.Option(
            "--layer",
            help="all, service-level, supply or model. Layers run in the order listed.",
        ),
    ] = "all",
    trials: Annotated[
        int | None,
        typer.Option("--trials", help="Override the trial budget for every layer run."),
    ] = None,
    folds: Annotated[int, typer.Option("--folds", help="Rolling-origin folds to tune on.")] = 3,
    confirm: Annotated[
        bool,
        typer.Option(
            "--confirm/--no-confirm",
            help="After tuning, read the evaluation week once with the settings fixed.",
        ),
    ] = True,
) -> None:
    """Fit the service level, the supply choices and the model to simulated cost."""
    from fresh.tune import LAYERS
    from fresh.tune_report import confirm as confirm_on_eval
    from fresh.tune_report import run

    wanted = LAYERS if layer == "all" else (layer.replace("-", "_"),)
    unknown = [name for name in wanted if name not in LAYERS]
    if unknown:
        raise typer.BadParameter(
            f"unknown layer {unknown[0]!r}; expected one of {LAYERS} or 'all'"
        )
    budget = dict.fromkeys(LAYERS, trials) if trials is not None else None
    result = run(
        layers=wanted, folds=tuple(f"fold_{n}" for n in range(1, folds + 1)), trials=budget
    )
    for key, path in result.made.items():
        typer.echo(f"{key}: {path}")
    if confirm:
        # The evaluation week is read after the settings are fixed and never before.
        # Nothing downstream re-tunes on what it says; ADR 0010 records why.
        held = confirm_on_eval()
        for key, path in held.made.items():
            typer.echo(f"{key}: {path}")


@app.command("tune-crosscheck", hidden=True)
def tune_crosscheck_cmd() -> None:
    """Re-score the policies at a common case pack, from the tables already written."""
    from fresh.tune_report import pack_crosscheck

    for key, path in pack_crosscheck().items():
        typer.echo(f"{key}: {path}")


@app.command("retune-figures", hidden=True)
def retune_figures_cmd() -> None:
    """Rebuild the tuning summary and figures from the record, without refitting."""
    from fresh.tune_report import rebuild

    for key, path in rebuild().items():
        typer.echo(f"{key}: {path}")


@app.command("confirm")
def confirm_cmd(split: ForecastSetOption = "eval") -> None:
    """Score the tuned settings on a held-out week, once, after tuning has finished."""
    from fresh.tune_report import confirm as confirm_on_eval

    for name in _forecast_sets(split):
        held = confirm_on_eval(split=name)
        for key, path in held.made.items():
            typer.echo(f"{key}: {path}")


@app.command("dashboard")
def dashboard_cmd(
    port: Annotated[int, typer.Option("--port", help="Port to serve the dashboard on.")] = 8501,
    headless: Annotated[
        bool, typer.Option("--headless", help="Do not open a browser window.")
    ] = False,
) -> None:
    """Serve the dashboard locally from the committed result tables."""
    import subprocess
    import sys

    from fresh.config import REPO_ROOT

    # Streamlit owns the process once it starts, so this hands over rather than
    # returning. Going through `-m streamlit` keeps it on this interpreter's venv.
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(REPO_ROOT / "streamlit_app.py"),
        "--server.port",
        str(port),
        "--server.headless",
        "true" if headless else "false",
    ]
    raise typer.Exit(subprocess.call(command, cwd=REPO_ROOT))


@app.callback()
def main(
    log_level: Annotated[
        str, typer.Option("--log-level", help="DEBUG, INFO, WARNING, ERROR.")
    ] = "INFO",
) -> None:
    logs.setup(log_level)
