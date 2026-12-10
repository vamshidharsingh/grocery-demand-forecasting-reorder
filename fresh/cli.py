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


@app.callback()
def main(
    log_level: Annotated[
        str, typer.Option("--log-level", help="DEBUG, INFO, WARNING, ERROR.")
    ] = "INFO",
) -> None:
    logs.setup(log_level)
