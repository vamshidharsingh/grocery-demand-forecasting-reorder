"""The `fresh` command line. Every pipeline step is reachable from here."""

from __future__ import annotations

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


def _splits(split: str) -> tuple[str, ...]:
    known = tuple(data_config().source.files)
    if split == "all":
        return known
    if split not in known:
        raise typer.BadParameter(f"unknown split {split!r}; expected one of {known} or 'all'")
    return (split,)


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
    split: SplitOption = "eval",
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
    for name in _splits(split):
        result = run(name, model=model)
        for key, path in result.made.items():
            typer.echo(f"{key}: {path}")


@app.command("simulate")
def simulate_cmd(split: SplitOption = "eval") -> None:
    """Run four ordering policies through the same shelf and price the difference."""
    from fresh.simulate_report import run

    for name in _splits(split):
        result = run(name)
        for key, path in result.made.items():
            typer.echo(f"{key}: {path}")


@app.callback()
def main(
    log_level: Annotated[
        str, typer.Option("--log-level", help="DEBUG, INFO, WARNING, ERROR.")
    ] = "INFO",
) -> None:
    logs.setup(log_level)
