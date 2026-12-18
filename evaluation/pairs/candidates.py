"""Candidate generation: top-k catalog products by character-trigram cosine on names.

Deliberately independent of the runtime retriever in ``src/catalog``. Ties are broken
by product id, so the ranking is deterministic.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .text import cosine, norm, trigrams

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_DB = REPO_ROOT / "data" / "catalog.db"
ENTRIES_JSON = REPO_ROOT / "data" / "ProductEntry.json"


@dataclass(frozen=True)
class Product:
    product_id: int
    name: str
    brand: str | None
    category: str | None

    def record(self) -> dict:
        return {
            "product_id": self.product_id,
            "name": self.name,
            "brand": self.brand,
            "category": self.category,
        }


def load_catalog(path: Path = CATALOG_DB) -> list[Product]:
    """Read ``Product`` through a read-only connection; the pristine file is never written."""
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT Id, Name, Brand, Category FROM Product ORDER BY Id"
        ).fetchall()
    finally:
        connection.close()
    return [Product(int(r[0]), r[1], r[2], r[3]) for r in rows]


def load_entries(path: Path = ENTRIES_JSON) -> list[dict]:
    """Seller entries in file order, mapped to the shared Python field names."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        {
            "seller_name": item.get("SellerName"),
            "seller_product_id": item.get("Id"),
            "name": item.get("Name"),
            "brand": item.get("Brand"),
            "category": item.get("Category"),
        }
        for item in raw
    ]


class CandidateIndex:
    """Inverted trigram index over catalog names."""

    def __init__(self, products: list[Product]):
        self.products = products
        self.by_id = {p.product_id: p for p in products}
        self._vectors = {}
        self._norms = {}
        self._postings: dict[str, list[int]] = defaultdict(list)
        for product in products:
            vector = trigrams(product.name)
            self._vectors[product.product_id] = vector
            self._norms[product.product_id] = norm(vector)
            for gram in vector:
                self._postings[gram].append(product.product_id)

    def top_k(
        self, name: str | None, k: int = 10, exclude: set[int] | None = None
    ) -> list[tuple[int, float]]:
        """Return ``(product_id, cosine)`` for the k best products, best first."""
        query = trigrams(name)
        query_norm = norm(query)
        seen: set[int] = set()
        for gram in query:
            seen.update(self._postings.get(gram, ()))
        if exclude:
            seen -= exclude
        scored = [
            (pid, cosine(query, self._vectors[pid], query_norm, self._norms[pid])) for pid in seen
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [(pid, round(score, 6)) for pid, score in scored[:k]]

    def neighbours(self, product_id: int, k: int) -> list[tuple[int, float]]:
        return self.top_k(self.by_id[product_id].name, k=k, exclude={product_id})
