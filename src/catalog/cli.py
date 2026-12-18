import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

import typer

from catalog.consolidate import Report, consolidate_file
from catalog.matcher import MatcherError, load_matcher

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """Consolidate seller product entries into a SQLite catalog."""


@app.command()
def ingest(
    db: Path = typer.Option(..., exists=True, dir_okay=False, help="Copy of the catalog."),
    input: Path = typer.Option(..., exists=True, dir_okay=False, help="JSON array of entries."),
    matcher: Path | None = typer.Option(None, help="Fitted matcher (artifacts/matcher.json)."),
    as_json: bool = typer.Option(False, "--json", help="Print the report as one JSON object."),
) -> None:
    """Migrate the catalog, consolidate every entry and print a report."""
    try:
        fitted = load_matcher(matcher) if matcher else None
        report = consolidate_file(db, input, fitted)
    except (OSError, ValueError, sqlite3.Error, MatcherError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from error
    if as_json:
        typer.echo(json.dumps(to_json(report), ensure_ascii=False))
    else:
        print_report(report)


def to_json(report: Report) -> dict:
    return {
        "counts": report.counts(),
        "before": report.before,
        "after": report.after,
        "entries": [{"index": i, **asdict(r)} for i, r in enumerate(report.results)],
    }


def print_report(report: Report) -> None:
    typer.echo(f"{len(report.results)} entries")
    for status, number in report.counts().items():
        typer.echo(f"  {status:<15}{number}")
    for table in report.before:
        typer.echo(f"{table}: {report.before[table]} -> {report.after[table]}")

    created = [r for r in report.results if r.status == "CREATED"]
    if created:
        typer.echo("\nCreated products:")
        for r in created:
            typer.echo(f"  {r.product_id}  {r.name!r} ({r.seller_name} {r.seller_product_id})")

    flagged = [
        (i, r) for i, r in enumerate(report.results) if r.status in ("NEEDS_REVIEW", "INVALID")
    ]
    if flagged:
        typer.echo("\nNeeds attention:")
        for i, r in flagged:
            typer.echo(f"  #{i} {r.status} {r.name!r}: {r.reason}")
            if r.product_id is not None:
                score = "" if r.score is None else f", score {r.score:.3f}"
                typer.echo(f"      candidate: product {r.product_id}{score}")
