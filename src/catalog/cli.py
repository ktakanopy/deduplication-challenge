import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

import typer

from catalog.consolidate import Report, consolidate_file
from catalog.matcher import DEFAULT_MATCHER, MatcherError, make_matcher
from catalog.matcher import setup_problem as matcher_setup_problem
from catalog.retrieval import DEFAULT_RETRIEVER, RetrieverError, make_retriever
from catalog.retrieval import setup_problem as retriever_setup_problem

SETUP_HINT = (
    "labse and laya need the setup steps in the README. "
    "To import without them: --retriever tfidf --matcher splink"
)

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """Consolidate seller product entries into a SQLite catalog."""


@app.command()
def ingest(
    db: Path = typer.Option(..., exists=True, dir_okay=False, help="Copy of the catalog."),
    input: Path = typer.Option(..., exists=True, dir_okay=False, help="JSON array of entries."),
    matcher: str = typer.Option(
        DEFAULT_MATCHER,
        help="How to score the candidates: laya or splink. With none, only exact names link.",
    ),
    matcher_file: Path | None = typer.Option(
        None, help="Fitted numbers of the matcher. Default: artifacts/<matcher>.json."
    ),
    retriever: str | None = typer.Option(
        None,
        help="How to find the candidates: labse or tfidf.",
        show_default=DEFAULT_RETRIEVER,
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the report as one JSON object."),
) -> None:
    """Migrate the catalog, consolidate every entry and print a report."""
    exact_only = matcher == "none"
    if exact_only and (matcher_file or retriever):
        raise typer.BadParameter("--matcher-file and --retriever need a matcher, not none")
    retriever = retriever or DEFAULT_RETRIEVER
    if not exact_only:
        # Checked before loading anything: loading LaBSE when it is not downloaded would quietly
        # start a 1.9 GB download, and a missing Laya would fail only after the catalog is read.
        problems = [
            problem
            for problem in (
                retriever_setup_problem(retriever),
                matcher_setup_problem(matcher, matcher_file),
            )
            if problem
        ]
        if problems:
            for problem in problems:
                typer.echo(f"error: {problem}", err=True)
            typer.echo(SETUP_HINT, err=True)
            raise typer.Exit(1)
    try:
        scorer = None if exact_only else make_matcher(matcher, matcher_file)
        finder = None if exact_only else make_retriever(retriever)
        report = consolidate_file(db, input, scorer, finder)
    except (OSError, ValueError, sqlite3.Error, MatcherError, RetrieverError) as error:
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
