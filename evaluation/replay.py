"""Entry-level evaluation: retrieval recall and the importer's decisions against known answers."""

import shutil
import tempfile
from contextlib import closing
from pathlib import Path

import pandas as pd

from catalog import db
from catalog.consolidate import consolidate_file
from catalog.db import Product
from catalog.matcher import SplinkMatcher
from evaluation.dataset import DATA


def catalog_products(path: Path = DATA / "catalog.db") -> list[Product]:
    """Read-only: the products of the pristine catalog."""
    with closing(db.connect(path)) as connection:
        return db.products(connection)


def outcome(
    status: str, product_id: int | None, expected: int | None, created: frozenset[int] = frozenset()
) -> str:
    """Classify one decision against the known answer.

    `created` holds products an earlier run inserted: linking a new product's entry to one of
    them again is correct, linking an entry with a known product to one is a duplicate.
    """
    if status == "NEEDS_REVIEW":
        return "review"
    if status in ("LINKED", "ALREADY_LINKED"):
        if product_id in created:
            return "correct new" if expected is None else "duplicate created"
        if expected is None or product_id != expected:
            return "false merge"
        return "correct link"
    if status == "CREATED":
        return "correct new" if expected is None else "duplicate created"
    return str(status).lower()


def run_importer(
    matcher: SplinkMatcher | None,
    gold: pd.DataFrame,
    catalog_db: Path = DATA / "catalog.db",
    entries: Path = DATA / "ProductEntry.json",
    runs: int = 2,
) -> tuple[list[pd.DataFrame], list[dict[str, int]]]:
    """Run the real importer on a temporary copy of the catalog, `runs` times in a row.

    Returns each run's decisions joined to gold_file.jsonl, and the table sizes before the first
    run and after each run.
    """
    with tempfile.TemporaryDirectory() as directory:
        copy = Path(directory) / "catalog.db"
        shutil.copyfile(catalog_db, copy)
        original = {product.id for product in catalog_products(copy)}
        results, sizes = [], []
        for _ in range(runs):
            report = consolidate_file(copy, entries, matcher)
            if not sizes:
                sizes.append(report.before)
            sizes.append(report.after)
            frame = pd.DataFrame(
                {
                    "entry_index": range(len(report.results)),
                    "status": [r.status for r in report.results],
                    "product_id": [r.product_id for r in report.results],
                    "score": [r.score for r in report.results],
                    "reason": [r.reason for r in report.results],
                }
            ).merge(gold, on="entry_index", how="left")
            created = frozenset(p.id for p in catalog_products(copy)) - original
            expected = frame["expected_product_id"].astype("Int64")
            frame["outcome"] = [
                outcome(
                    s, int(p) if pd.notna(p) else None, int(e) if pd.notna(e) else None, created
                )
                for s, p, e in zip(frame["status"], frame["product_id"], expected, strict=True)
            ]
            results.append(frame)
    return results, sizes
