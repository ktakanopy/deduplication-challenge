"""Synthetic seller-style rewrites of catalog products (training only).

Two kinds per sampled product:

* ``rules``: seeded noise that mirrors what the supplied file shows (extra spaces, quote
  and inch-mark variants, accents) plus variants sellers plausibly produce (brand case and
  punctuation, dropped brand, category synonym, name case). None of these operations
  removes a token that tells two products apart, so a rewrite stays the same product.
* ``judge``: rewrites written by the judge model (word order, abbreviation, Portuguese),
  read from ``evaluation/data/judge_rewrites.jsonl``.

The noise encodes our guess at how sellers vary. That is a stated weakness of this source.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from .candidates import Product

CATEGORY_SYNONYMS = {
    "Accessories": "Acessórios",
    "Apparel": "Clothing",
    "Audio": "Sound & Audio",
    "Automotive": "Car Accessories",
    "Baby Products": "Baby",
    "Bags": "Luggage & Bags",
    "Bathroom": "Bath",
    "Beach": "Beach & Pool",
    "Bedding": "Bed & Bath",
    "Cables": "Cables & Adapters",
    "Cleaning": "Cleaning Supplies",
    "Components": "PC Components",
    "Computers": "Computing",
    "Crafts": "Arts & Crafts",
    "Electronics": "Eletrônicos",
    "Fitness": "Exercise & Fitness",
    "Footwear": "Shoes",
    "Furniture": "Home Furniture",
    "Gaming": "Video Games",
    "Garden": "Lawn & Garden",
    "Home": "Home & Living",
    "Home Appliances": "Appliances",
    "Home Decor": "Decor",
    "Kitchen": "Kitchen & Dining",
    "Lighting": "Lamps & Lighting",
    "Medical": "Health & Medical",
    "Monitors": "Displays",
    "Musical Instruments": "Music",
    "Networking": "Network",
    "Office": "Office Supplies",
    "Outdoor": "Outdoors",
    "Personal Care": "Beauty & Personal Care",
    "Pet Care": "Pet Supplies",
    "Photography": "Cameras & Photo",
    "Smart Home": "Home Automation",
    "Sports": "Sports & Outdoors",
    "Storage": "Data Storage",
    "Supplements": "Vitamins & Supplements",
    "Tablets": "Tablet",
    "Tools": "Tools & Home Improvement",
    "Toys": "Toys & Games",
    "Watches": "Wristwatches",
    "Wearables": "Wearable Tech",
}

ACCENTED_WORDS = {
    "camera": "câmera",
    "cafe": "café",
    "creme": "crème",
    "puree": "purée",
    "saute": "sauté",
    "decor": "décor",
    "pate": "pâté",
    "jalapeno": "jalapeño",
    "pina": "piña",
    "nino": "niño",
    "audio": "áudio",
    "video": "vídeo",
}
_VOWEL_ACCENTS = {"a": "á", "e": "é", "i": "í", "o": "ó", "u": "ú"}


def _double_space(rec: dict, rng: random.Random) -> dict | None:
    words = rec["name"].split(" ")
    if len(words) < 2:
        return None
    gap = rng.randrange(1, len(words))
    return {**rec, "name": " ".join(words[:gap]) + "  " + " ".join(words[gap:])}


def _quote_variant(rec: dict, rng: random.Random) -> dict | None:
    if '"' not in rec["name"]:
        return None
    # The file shows '' and a dropped mark; the typographic quote is a third common form.
    replacement = rng.choice(["''", "", "\u201d"])
    return {**rec, "name": rec["name"].replace('"', replacement)}


def _accent(rec: dict, rng: random.Random) -> dict | None:
    words = rec["name"].split(" ")
    for i, word in enumerate(words):
        lowered = word.lower()
        if lowered in ACCENTED_WORDS:
            accented = ACCENTED_WORDS[lowered]
            if word[:1].isupper():
                accented = accented[:1].upper() + accented[1:]
            words[i] = accented
            return {**rec, "name": " ".join(words)}
    eligible = [i for i, w in enumerate(words) if len(w) >= 5 and w.isalpha()]
    if not eligible:
        return None
    i = rng.choice(eligible)
    word = words[i]
    vowels = [j for j, ch in enumerate(word) if ch in _VOWEL_ACCENTS and j > 0]
    if not vowels:
        return None
    j = rng.choice(vowels)
    words[i] = word[:j] + _VOWEL_ACCENTS[word[j]] + word[j + 1 :]
    return {**rec, "name": " ".join(words)}


def _brand_case(rec: dict, rng: random.Random) -> dict | None:
    brand = rec["brand"]
    if not brand:
        return None
    new = brand.upper() if brand != brand.upper() else brand.title()
    if rng.random() < 0.3 and brand != brand.lower():
        new = brand.lower()
    if new == brand:
        return None
    name = rec["name"].replace(brand, new) if brand in rec["name"] else rec["name"]
    return {**rec, "brand": new, "name": name}


def _brand_punctuation(rec: dict, rng: random.Random) -> dict | None:
    brand = rec["brand"]
    if not brand:
        return None
    new = brand.replace("+", " & ")
    if rng.random() < 0.5:
        new = new.replace(" & ", " and ")
    new = new.replace("-", rng.choice([" ", ""])).replace(".", "")
    new = " ".join(new.split())
    if new == brand:
        return None
    return {**rec, "brand": new}


def _drop_brand(rec: dict, rng: random.Random) -> dict | None:
    if not rec["brand"]:
        return None
    return {**rec, "brand": None}


def _category_synonym(rec: dict, rng: random.Random) -> dict | None:
    synonym = CATEGORY_SYNONYMS.get(rec["category"] or "")
    if not synonym:
        return None
    return {**rec, "category": synonym}


def _name_case(rec: dict, rng: random.Random) -> dict | None:
    name = rec["name"]
    new = name.lower() if rng.random() < 0.6 else name.upper()
    return None if new == name else {**rec, "name": new}


def _edge_whitespace(rec: dict, rng: random.Random) -> dict | None:
    return {**rec, "name": rng.choice([" ", "", "  "]) + rec["name"] + rng.choice([" ", "  "])}


RULE_OPS = {
    "double_space": _double_space,
    "quote_variant": _quote_variant,
    "accent": _accent,
    "brand_case": _brand_case,
    "brand_punctuation": _brand_punctuation,
    "drop_brand": _drop_brand,
    "category_synonym": _category_synonym,
    "name_case": _name_case,
    "edge_whitespace": _edge_whitespace,
}
# The first three are the variations observed in the supplied file; weight them up.
_OP_WEIGHTS = {
    "double_space": 4,
    "quote_variant": 4,
    "accent": 3,
    "brand_case": 2,
    "brand_punctuation": 2,
    "drop_brand": 2,
    "category_synonym": 2,
    "name_case": 1,
    "edge_whitespace": 1,
}


def rule_rewrites(product: Product, seed: int, count: int = 2) -> list[dict]:
    """Return ``count`` distinct noisy records for a product, each with its ``ops`` list."""
    rng = random.Random(f"{seed}-rules-{product.product_id}")
    original = {"name": product.name, "brand": product.brand, "category": product.category}
    names = sorted(_OP_WEIGHTS)
    weights = [_OP_WEIGHTS[n] for n in names]
    seen = {json.dumps(original, sort_keys=True)}
    out: list[dict] = []
    for _ in range(200):
        if len(out) == count:
            break
        n_ops = 1 if rng.random() < 0.55 else 2
        ops: list[str] = []
        record = dict(original)
        for _ in range(n_ops):
            op = rng.choices(names, weights)[0]
            if op in ops:
                continue
            changed = RULE_OPS[op](record, rng)
            if changed is not None and changed != record:
                record = changed
                ops.append(op)
        key = json.dumps(record, sort_keys=True)
        if ops and key not in seen:
            seen.add(key)
            out.append({"record": record, "ops": ops})
    return out


def load_judge_rewrites(path: Path) -> dict[int, dict]:
    """Judge-written rewrites keyed by product id; empty if the file does not exist yet."""
    if not path.exists():
        return {}
    rewrites: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rewrites[int(row["product_id"])] = row
    return rewrites
