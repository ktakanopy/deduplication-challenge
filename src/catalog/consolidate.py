"""Consolidate a file of seller entries into the catalog.

For each entry:
1. Exact step: look the normalized name up in the catalog. One product with a compatible brand
   links; two go to review. When an exact match exists the model is not consulted.
2. Otherwise score the nearest catalog products with the fitted model (when there is one).
3. Decide: link, create a new product, or send the entry to review.
4. Write the link (and the new product), unless this seller Id is already linked.

The whole file is one transaction: either every entry is written or nothing changes.
"""

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from catalog import db
from catalog.db import Product
from catalog.matcher import (
    Matcher,
    brands_conflict,
    cosine,
    decide,
    match_probability,
    normalize_name,
    trigrams,
)

STATUSES = ("LINKED", "ALREADY_LINKED", "CREATED", "NEEDS_REVIEW", "INVALID")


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
class Result:
    status: str
    reason: str
    product_id: int | None = None  # linked or created product; the best candidate for review
    score: float | None = None
    name: str | None = None
    seller_name: str | None = None
    seller_product_id: str | None = None


@dataclass
class Report:
    results: list[Result]  # one per input element, in file order
    before: dict[str, int]
    after: dict[str, int]

    def counts(self) -> dict[str, int]:
        found = Counter(result.status for result in self.results)
        return {status: found[status] for status in STATUSES}


class Catalog:
    """The catalog products in memory, indexed by normalized name and by character trigrams.

    `product_counts` holds, for each trigram, how many products contain it. TF-IDF needs it to
    give rare trigrams more weight than common ones.
    """

    def __init__(self, products: list[Product]):
        self.by_name: defaultdict[str, list[Product]] = defaultdict(list)
        self.trigrams: list[tuple[Product, Counter[str]]] = []
        self.product_counts: Counter[str] = Counter()
        for product in products:
            self.add(product)

    def add(self, product: Product) -> None:
        self.by_name[normalize_name(product.name)].append(product)
        grams = trigrams(product.name)
        self.trigrams.append((product, grams))
        self.product_counts.update(grams.keys())

    def exact_matches(self, entry: SellerEntry) -> list[Product]:
        """Products with the same normalized name and no conflicting brand."""
        same_name = self.by_name.get(normalize_name(entry.name), [])
        return [p for p in same_name if not brands_conflict(entry.brand, p.brand)]

    def nearest(self, name: str, k: int) -> list[Product]:
        """The k products with the most similar name: cosine of TF-IDF trigram vectors.

        Ties go to the lower product id.
        """
        query = trigrams(name)
        total = len(self.trigrams)
        # A trigram in few products says more about the name than one found everywhere.
        idf = {
            gram: math.log((1 + total) / (1 + self.product_counts[gram])) + 1
            for gram in self.product_counts.keys() | query.keys()
        }

        def tf_idf(grams: Counter[str]) -> dict[str, float]:
            return {gram: count * idf[gram] for gram, count in grams.items()}

        query_vector = tf_idf(query)
        scored = [(cosine(query_vector, tf_idf(g)), p.id, p) for p, g in self.trigrams]
        scored = sorted((s for s in scored if s[0] > 0), key=lambda s: (-s[0], s[1]))
        return [product for _, _, product in scored[:k]]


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
        # The name alone does not pick one product. Example: the entry has no brand, and the
        # catalog has this name under two brands. A person has to choose.
        ids = [product.id for product in exact]
        reason = f"several products have this exact name: {ids}"
        return Result(
            status="NEEDS_REVIEW",
            reason=reason,
            product_id=ids[0],
            score=1.0,
            **seller,
        )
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

    # 2. Score the nearest products with the fitted model, best first (ties: lower id).
    candidates = catalog.nearest(entry.name, matcher.top_k)
    ranked = sorted(
        ((match_probability(entry, product, matcher), product.id) for product in candidates),
        key=lambda pair: (-pair[0], pair[1]),
    )
    # 3. Link, create or review.
    status, reason = decide(ranked, matcher)
    best_score, best_id = ranked[0] if ranked else (None, None)
    product_id = best_id if status != "CREATED" else None
    return Result(
        status=status,
        reason=reason,
        product_id=product_id,
        score=best_score,
        **seller,
    )


def consolidate(connection, entry: SellerEntry, catalog: Catalog, matcher) -> Result:
    """Steps 1 to 4 for one entry."""
    result = match(entry, catalog, matcher)
    # 4. Write.
    if result.status == "NEEDS_REVIEW":
        return result

    # This seller already listed this Id. Same product: nothing to do. Anything else contradicts
    # the stored link, so write nothing and let a person look.
    existing = db.linked_product(connection, entry.seller_name, entry.seller_product_id)
    if existing is not None:
        if result.status == "LINKED" and result.product_id == existing:
            result.status, result.reason = "ALREADY_LINKED", "seller id already linked"
        else:
            proposed = result.product_id if result.status == "LINKED" else "a new product"
            result.status = "NEEDS_REVIEW"
            result.reason = f"seller id is linked to {existing}, entry resolves to {proposed}"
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


def consolidate_file(db_path: Path, input_path: Path, matcher: Matcher | None = None) -> Report:
    entries = read_entries(input_path)
    connection = db.connect(db_path)
    try:
        db.migrate(connection)
        before = {table: db.count(connection, table) for table in ("Product", "SellerProduct")}
        catalog = Catalog(db.products(connection))
        results = []
        with connection:  # one transaction: commit at the end, roll back on any error
            for entry in entries:
                if isinstance(entry, str):
                    results.append(Result("INVALID", entry))
                    continue
                results.append(consolidate(connection, entry, catalog, matcher))
        after = {table: db.count(connection, table) for table in ("Product", "SellerProduct")}
    finally:
        connection.close()
    return Report(results, before, after)
