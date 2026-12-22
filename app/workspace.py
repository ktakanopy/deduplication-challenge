"""A throwaway copy of the catalog for the app.

The app never touches data/catalog.db. It copies it to a temporary folder, runs the importer on
the copy, and reads the copy to show the catalog. `reset` copies the original again.
"""

import shutil
import tempfile
import time
from collections.abc import Collection
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from catalog import db
from catalog.consolidate import Catalog, Result, SellerEntry, consolidate, predict
from catalog.db import Product
from catalog.matcher import Matcher
from catalog.retrieval import make_retriever


@dataclass
class Run:
    """One analysis or one insertion, with everything the screen shows about it."""

    entry: SellerEntry
    result: Result
    retriever: str
    matcher: str
    threshold: float  # the matcher's link threshold
    exact: list[Product]  # the products with this exact name, before anything was written
    seconds: float
    written: bool  # True for an insertion, False for an analysis, which writes nothing
    before: dict[str, int]
    after: dict[str, int]
    ignored: tuple[str, ...] = ()  # the columns an analysis was also asked to leave out
    reduced: Result | None = None  # the decision without them


class Workspace:
    def __init__(self, source: Path):
        self.source = source
        self.folder = tempfile.TemporaryDirectory(prefix="catalog-app-")
        self.path = Path(self.folder.name) / "catalog.db"
        self.reset()

    def reset(self) -> None:
        shutil.copyfile(self.source, self.path)
        with closing(db.connect(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            db.migrate(connection)
        self.catalogs: dict[str, Catalog] = {}  # retriever name -> the catalog it indexes
        self.changed: dict[int, str] = {}  # product id -> "created" or "linked", this session
        self.log: list[Run] = []
        self.original = self.counts()

    # --- Reading ------------------------------------------------------------------------------

    def counts(self) -> dict[str, int]:
        with closing(db.connect(self.path)) as connection:
            return {table: db.count(connection, table) for table in ("Product", "SellerProduct")}

    def products(self) -> dict[int, Product]:
        with closing(db.connect(self.path)) as connection:
            return {product.id: product for product in db.products(connection)}

    def table(self) -> pd.DataFrame:
        """Every product with the number of sellers linked to it."""
        query = """
            SELECT p.Id AS id, p.Name AS name, p.Brand AS brand, p.Category AS category,
                   COUNT(s.Id) AS sellers
            FROM Product p LEFT JOIN SellerProduct s ON s.ProductId = p.Id
            GROUP BY p.Id ORDER BY p.Id"""
        with closing(db.connect(self.path)) as connection:
            return pd.read_sql_query(query, connection)

    def sellers(self, product_id: int) -> pd.DataFrame:
        query = """
            SELECT SellerName AS seller, SellerProductId AS "seller product id"
            FROM SellerProduct WHERE ProductId = ? ORDER BY Id"""
        with closing(db.connect(self.path)) as connection:
            return pd.read_sql_query(query, connection, params=(product_id,))

    # --- The importer -------------------------------------------------------------------------

    def catalog(self, retriever: str) -> Catalog:
        """The catalog as one retriever indexes it. Built the first time it is asked for."""
        if retriever not in self.catalogs:
            with closing(db.connect(self.path)) as connection:
                products = db.products(connection)
            self.catalogs[retriever] = Catalog(products, make_retriever(retriever))
        return self.catalogs[retriever]

    def analyse(
        self,
        entry: SellerEntry,
        retriever: str,
        matcher: str,
        scorer: Matcher,
        ignore: Collection[str] = (),
    ) -> Run:
        """What the importer would do, and what it would do without some columns. Writes nothing."""
        return self.run(entry, retriever, matcher, scorer, write=False, ignore=ignore)

    def insert(self, entry: SellerEntry, retriever: str, matcher: str, scorer: Matcher) -> Run:
        """What the importer does: the same decision, and the rows are written."""
        return self.run(entry, retriever, matcher, scorer, write=True)

    def run(
        self,
        entry: SellerEntry,
        retriever: str,
        matcher: str,
        scorer: Matcher,
        write: bool,
        ignore: Collection[str] = (),
    ) -> Run:
        reduced = None
        catalog = self.catalog(retriever)
        exact = catalog.exact_matches(entry)
        before = self.counts()
        started = time.perf_counter()
        if write:
            try:
                with closing(db.connect(self.path)) as connection, connection:
                    result = consolidate(connection, entry, catalog, scorer)
            except Exception:
                self.catalogs.clear()  # the in-memory catalogs may be ahead of the database
                raise
        else:
            result, reduced = predict(entry, catalog, scorer, ignore)
        seconds = time.perf_counter() - started
        run = Run(
            entry, result, retriever, matcher, scorer.link_threshold,
            exact, seconds, write, before, self.counts(), tuple(ignore), reduced,
        )  # fmt: skip
        if write:
            self.record(run)
        return run

    def record(self, run: Run) -> None:
        self.log.append(run)
        status, product_id = run.result.status, run.result.product_id
        if status == "CREATED":
            # The other retrievers have not seen this product: they are built again when asked.
            self.catalogs = {run.retriever: self.catalogs[run.retriever]}
            self.changed[product_id] = "created"
        elif status == "LINKED":
            self.changed.setdefault(product_id, "linked")
