"""Hard cases to try in the app, and whether the importer got each one right.

The cases come from files the evaluation already has, so nothing is made up here:

- `sibling_products.tsv`: new products that look like a catalog product ("iPhone 14 Pro" next to
  "iPhone 15 Pro"), and the catalog product written another way.
- `portuguese_cases.jsonl`: catalog products named in Portuguese.
"""

import csv
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from catalog.consolidate import Result
from catalog.db import Product

DATA = Path(__file__).resolve().parents[1] / "evaluation" / "data"
SIBLINGS = DATA / "judge" / "sibling_products.tsv"
PORTUGUESE = DATA / "portuguese_cases.jsonl"

GROUPS = {
    "number": "New product: another number",
    "word": "New product: another word",
    "same": "Same product: written another way",
    "portuguese": "Same product: Portuguese name",
}


@dataclass(frozen=True)
class Case:
    group: str  # a key of GROUPS
    name: str
    brand: str | None
    category: str | None
    product_id: int  # the catalog product it looks like (a new product) or is (the same one)
    is_new: bool  # True: the right answer is to create a new product

    def expected(self, products: Mapping[int, Product]) -> str:
        target = f"#{self.product_id} {products[self.product_id].name}"
        if self.is_new:
            return f"a new product (it only looks like {target})"
        return f"a link to {target}"


def load_cases(products: Mapping[int, Product]) -> list[Case]:
    """Every case, with brand and category of the sibling cases taken from the catalog product."""
    cases = []
    with SIBLINGS.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            product = products[int(row["product_id"])]
            cases.append(
                Case(
                    group=row["kind"],
                    name=row["name"],
                    brand=product.brand,
                    category=product.category,
                    product_id=product.id,
                    is_new=row["kind"] != "same",
                )
            )
    with PORTUGUESE.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            cases.append(
                Case(
                    group="portuguese",
                    name=row["name"],
                    brand=row["brand"],
                    category=row["category"],
                    product_id=row["product_id"],
                    is_new=False,
                )
            )
    return cases


def in_group(cases: Sequence[Case], group: str | None) -> list[Case]:
    return [case for case in cases if group in (None, case.group)]


def random_case(cases: Sequence[Case], group: str | None = None) -> Case:
    return random.choice(in_group(cases, group))


def verdict(case: Case, result: Result) -> tuple[str, str]:
    """How the importer did on a case: ("right" | "wrong" | "missed" | "review", a sentence)."""
    linked = result.status in ("LINKED", "ALREADY_LINKED")
    if result.status == "NEEDS_REVIEW":
        return "review", "Sent to a person. Not wrong, but not automatic."
    if case.is_new:
        if result.status == "CREATED":
            return "right", "Right: it was created as a new product."
        return "wrong", (
            f"Wrong link: this is a new product, but it was linked to #{result.product_id}."
        )
    if linked and result.product_id == case.product_id:
        return "right", f"Right: it was linked to #{case.product_id}."
    if linked:
        return "wrong", (
            f"Wrong link: it is #{case.product_id}, but it was linked to #{result.product_id}."
        )
    return "missed", f"Duplicate: it is #{case.product_id}, but a new product was created."
