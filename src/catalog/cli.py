import json
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path

import typer

from catalog import db as database
from catalog.consolidate import (
    Catalog,
    Report,
    Result,
    consolidate_file,
    read_entries,
)
from catalog.consolidate import predict as predict_entry
from catalog.matcher import DEFAULT_MATCHER, MatcherError, make_matcher
from catalog.matcher import setup_problem as matcher_setup_problem
from catalog.retrieval import DEFAULT_RETRIEVER, RetrieverError, make_retriever
from catalog.retrieval import setup_problem as retriever_setup_problem

SETUP_HINT = (
    "labse and laya need the setup steps in the README. "
    "To import without them: --retriever tfidf --matcher splink"
)

app = typer.Typer(no_args_is_help=True)


class Column(StrEnum):
    """The columns `predict` can ignore. Not the name: without it there is nothing to search."""

    brand = "brand"
    category = "category"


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


@app.command()
def predict(
    db: Path = typer.Option(..., exists=True, dir_okay=False, help="The catalog. Only read."),
    input: Path = typer.Option(..., exists=True, dir_okay=False, help="JSON array of entries."),
    ignore: list[Column] = typer.Option(
        [], help="Column to leave out, as if the seller had not sent it. Can be repeated."
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the result as one JSON object."),
) -> None:
    """Show what TF-IDF and Splink would decide, with and without some columns. Writes nothing.

    Each entry is predicted on its own: products that earlier entries would create, and seller
    ids that are already linked, are not taken into account.
    """
    ignored = [column.value for column in dict.fromkeys(ignore)]
    try:
        entries = read_entries(input)
        scorer = make_matcher("splink")
        with closing(database.connect(db)) as connection:
            catalog = Catalog(database.products(connection), make_retriever("tfidf"))
    except (OSError, ValueError, sqlite3.Error) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from error
    predictions = []
    for entry in entries:
        if isinstance(entry, str):
            invalid = Result("INVALID", entry)
            predictions.append((invalid, invalid if ignored else None))
        else:
            predictions.append(predict_entry(entry, catalog, scorer, ignored))
    if as_json:
        document = {
            "ignored": ignored,
            "entries": [
                {"index": i, "all_columns": asdict(full), "ignoring": reduced and asdict(reduced)}
                for i, (full, reduced) in enumerate(predictions)
            ],
        }
        typer.echo(json.dumps(document, ensure_ascii=False))
    else:
        print_predictions(predictions, ignored)


def print_predictions(predictions: list[tuple[Result, Result | None]], ignored: list[str]) -> None:
    title = f"{len(predictions)} entries"
    typer.echo(f"{title}, ignoring: {', '.join(ignored)}" if ignored else title)
    full = Counter(result.status for result, _ in predictions)
    reduced = Counter(result.status for _, result in predictions if result)
    if ignored:
        typer.echo(f"  {'':<15}{'all columns':<13}ignoring")
    for status in ("LINKED", "CREATED", "INVALID"):
        line = f"  {status:<15}{full[status]:<13}{reduced[status] if ignored else ''}"
        typer.echo(line.rstrip())
    if not ignored:
        return
    changed = [(a, b) for a, b in predictions if b and a.decision != b.decision]
    typer.echo(f"\nChanged decisions: {len(changed)}")
    for a, b in changed:
        typer.echo(f"  {a.name!r}: {describe(a)} -> {describe(b)}")


def describe(result: Result) -> str:
    """The decision in a few words: "LINKED 21 (0.957)"."""
    product = f" {result.product_id}" if result.product_id is not None else ""
    score = f" ({result.score:.3f})" if result.score is not None else ""
    return f"{result.status}{product}{score}"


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

    skipped = [(i, r) for i, r in enumerate(report.results) if r.status == "INVALID"]
    if skipped:
        typer.echo("\nNot imported:")
        for i, r in skipped:
            typer.echo(f"  #{i} {r.name!r}: {r.reason}")
