"""Consolidate a file of seller entries into the catalog.

For each entry:
1. Exact step: look the normalized name up in the catalog. One product with a compatible brand
   links, and the model is not consulted.
2. Otherwise the retriever finds the nearest catalog products and the matcher scores them (when
   there is a matcher). Both are strategies you can swap: see retrieval.py and matcher.py.
3. Decide: link to the best candidate, or create a new product.
4. Write the link (and the new product), unless this seller Id is already linked.

The whole file is one transaction: either every entry is written or nothing changes.
"""

import json
from collections import Counter, defaultdict
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from catalog import db
from catalog.db import Product
from catalog.matcher import Matcher, brands_conflict, decide, normalize_name
from catalog.retrieval import Hit, Retriever, TfidfRetriever

STATUSES = ("LINKED", "ALREADY_LINKED", "CREATED", "INVALID")


class SellerEntry(BaseModel):
    """One element of ProductEntry.json. The seller's Id is an opaque string, kept as given."""

    model_config = ConfigDict(populate_by_name=True, frozen=True)

    seller_product_id: str = Field(alias="Id", min_length=1)
    seller_name: str = Field(alias="SellerName")
    name: str = Field(alias="Name")
    brand: str | None = Field(default=None, alias="Brand")
    category: str | None = Field(default=None, alias="Category")

    @field_validator("seller_name", "name")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must contain text")
        return value


@dataclass
class Candidate:
    """A product the retriever found, with its similarity and the matcher's score."""

    product: Product
    similarity: float  # the retriever's: how close the names are
    score: float  # the matcher's: how likely it is the same product


@dataclass
class Result:
    status: str
    reason: str
    product_id: int | None = None  # the linked or created product
    score: float | None = None
    name: str | None = None
    seller_name: str | None = None
    seller_product_id: str | None = None
    # What the retriever found and the matcher scored, in the retriever's order. Empty when the
    # exact step decided, or when there is no matcher.
    candidates: list[Candidate] = field(default_factory=list)

    @property
    def decision(self) -> tuple[str, int | None]:
        """What was decided, whatever the score: two results with the same one agree."""
        return self.status, self.product_id


@dataclass
class Report:
    results: list[Result]  # one per input element, in file order
    before: dict[str, int]
    after: dict[str, int]

    def counts(self) -> dict[str, int]:
        found = Counter(result.status for result in self.results)
        return {status: found[status] for status in STATUSES}


class Catalog:
    """The catalog products in memory, indexed by normalized name and by a retriever.

    The name index serves the exact step. The retriever (TF-IDF unless told otherwise) serves
    the nearest-products search.
    """

    def __init__(self, products: list[Product], retriever: Retriever | None = None):
        self.by_name: defaultdict[str, list[Product]] = defaultdict(list)
        self.retriever = retriever or TfidfRetriever()
        for product in products:
            self.by_name[normalize_name(product.name)].append(product)
        self.retriever.add(products)

    def add(self, product: Product) -> None:
        self.by_name[normalize_name(product.name)].append(product)
        self.retriever.add([product])

    def exact_matches(self, entry: SellerEntry) -> list[Product]:
        """Products with the same normalized name and no conflicting brand."""
        same_name = self.by_name.get(normalize_name(entry.name), [])
        return [p for p in same_name if not brands_conflict(entry.brand, p.brand)]

    def search(self, name: str, k: int) -> list[Hit]:
        """The k products most similar to the name, as the retriever sees it, with similarity."""
        return self.retriever.nearest(name, k)

    def nearest(self, name: str, k: int) -> list[Product]:
        return [product for product, _ in self.search(name, k)]


def match(entry: SellerEntry, catalog: Catalog, matcher: Matcher | None) -> Result:
    """Steps 1 to 3: what the entry should become. Writes nothing."""
    seller = {
        "name": entry.name,
        "seller_name": entry.seller_name,
        "seller_product_id": entry.seller_product_id,
    }
    # 1. Exact step.
    exact = catalog.exact_matches(entry)
    if len(exact) > 1:
        # Several products have this name: the entry has no brand, and the catalog has the name
        # under two brands. Nothing in the entry tells them apart, so a model would pick one by
        # chance. A wrong link is worse than a duplicate, so a product is created.
        reason = "several products have this exact name, and the entry cannot tell them apart"
        return Result(status="CREATED", reason=reason, **seller)
    if exact:
        return Result(
            status="LINKED",
            reason="exact name match",
            product_id=exact[0].id,
            score=1.0,
            **seller,
        )
    if matcher is None:
        return Result(status="CREATED", reason="no exact name match", **seller)

    # 2. The retriever finds the nearest products, the matcher scores them, best first (ties:
    # lower id).
    hits = catalog.search(entry.name, matcher.top_k)
    scores = matcher.score(entry, [product for product, _ in hits])
    candidates = [
        Candidate(product, similarity, score) for (product, similarity), score in zip(hits, scores)
    ]
    ranked = sorted(
        ((c.score, c.product.id) for c in candidates), key=lambda pair: (-pair[0], pair[1])
    )
    # 3. Link or create.
    status, reason = decide(ranked, matcher)
    best_score, best_id = ranked[0] if ranked else (None, None)
    product_id = best_id if status != "CREATED" else None
    return Result(
        status=status,
        reason=reason,
        product_id=product_id,
        score=best_score,
        candidates=candidates,
        **seller,
    )


def predict(
    entry: SellerEntry, catalog: Catalog, matcher: Matcher, ignore: Collection[str] = ()
) -> tuple[Result, Result | None]:
    """The decision with every column, and the one without the ignored ones. Writes nothing.

    `ignore` holds "brand", "category" or both. They are emptied in the entry, as if the seller
    had not sent them; the catalog keeps its own. With nothing to ignore, the second is None.
    """
    result = match(entry, catalog, matcher)
    if not ignore:
        return result, None
    return result, match(entry.model_copy(update=dict.fromkeys(ignore)), catalog, matcher)


def consolidate(connection, entry: SellerEntry, catalog: Catalog, matcher) -> Result:
    """Steps 1 to 4 for one entry."""
    result = match(entry, catalog, matcher)
    # 4. Write.
    # This seller already listed this Id. Same product: nothing to do. Anything else contradicts
    # the stored link, so the entry is not imported: the stored link is never overwritten.
    existing = db.linked_product(connection, entry.seller_name, entry.seller_product_id)
    if existing is not None:
        if result.status == "LINKED" and result.product_id == existing:
            result.status, result.reason = "ALREADY_LINKED", "seller id already linked"
        else:
            proposed = result.product_id if result.status == "LINKED" else "a new product"
            result.status = "INVALID"
            result.reason = (
                f"seller id is already linked to {existing}, entry resolves to {proposed}"
            )
            result.product_id = existing
        return result

    if result.status == "CREATED":
        name = " ".join(entry.name.split())
        product = db.create_product(connection, name, entry.brand, entry.category)
        catalog.add(product)  # a later entry in the same file can link to it
        result.product_id = product.id
    db.link(connection, entry.seller_name, entry.seller_product_id, result.product_id)
    return result


def read_entries(path: Path) -> list[SellerEntry | str]:
    """Each element of the JSON array becomes an entry, or an error message if it is invalid."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array of entries")
    entries = []
    for element in data:
        try:
            entries.append(SellerEntry.model_validate(element))
        except ValidationError as error:
            problems = [
                f"{'.'.join(map(str, p['loc'])) or 'entry'}: {p['msg']}"
                for p in error.errors(include_url=False)
            ]
            entries.append("; ".join(problems))
    return entries


def consolidate_file(
    db_path: Path,
    input_path: Path,
    matcher: Matcher | None = None,
    retriever: Retriever | None = None,
) -> Report:
    entries = read_entries(input_path)
    connection = db.connect(db_path)
    try:
        results = []
        with connection:  # one transaction: commit at the end, roll back on any error
            # Take the write lock now, before migrating and reading the catalog. Another import on
            # the same file waits here until this one is saved, so it never decides from an old
            # catalog, and never rebuilds a table this one has just written to.
            connection.execute("BEGIN IMMEDIATE")
            db.migrate(connection)
            before = {table: db.count(connection, table) for table in ("Product", "SellerProduct")}
            catalog = Catalog(db.products(connection), retriever)
            for entry in entries:
                if isinstance(entry, str):
                    results.append(Result("INVALID", entry))
                    continue
                results.append(consolidate(connection, entry, catalog, matcher))
        after = {table: db.count(connection, table) for table in ("Product", "SellerProduct")}
    finally:
        connection.close()
    return Report(results, before, after)
