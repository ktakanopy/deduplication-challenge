"""Load the labelled pairs into one flat frame with features, slices and evaluation halves."""

import csv
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

import pandas as pd

from catalog.matcher import (
    brands_conflict,
    comparison_levels,
    cosine,
    jaro_winkler,
    normalize_name,
    trigrams,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LABELS = ROOT / "evaluation" / "data"
PAIRS = LABELS / "pairs.jsonl"
GOLD = LABELS / "gold_file.jsonl"
AUDIT = LABELS / "audit.csv"
SEED = 20261219

_WORD = re.compile(r"[^\W\d_]{3,}")
_TOKEN = re.compile(r"[^\W_]+")


def pair_features(
    entry_name: str,
    entry_brand: str | None,
    entry_category: str | None,
    candidate_name: str,
    candidate_brand: str | None,
    candidate_category: str | None,
) -> dict[str, float | str]:
    """The runtime comparison levels (level_*) plus three name similarities, for analysis."""
    levels = comparison_levels(
        entry_name, entry_brand, entry_category, candidate_name, candidate_brand, candidate_category
    )
    left, right = normalize_name(entry_name), normalize_name(candidate_name)
    tokens_left, tokens_right = set(_TOKEN.findall(left)), set(_TOKEN.findall(right))
    union = tokens_left | tokens_right
    return {
        **{f"level_{field}": level for field, level in levels.items()},
        "name_jaro_winkler": jaro_winkler(left, right),
        "name_token_jaccard": len(tokens_left & tokens_right) / len(union) if union else 0.0,
        "name_trigram_cosine": cosine(trigrams(left), trigrams(right)),
    }


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def text_or_none(value: object) -> str | None:
    """pandas turns a missing brand into NaN; the importer's records want None."""
    return value if isinstance(value, str) else None


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shares_a_word(entry_name: str, candidate_name: str) -> bool:
    """True when the names share a word of three or more letters after normalization.

    Used to tell a Portuguese cognate ("Roteador WiFi 6" / "Router WiFi 6": shares "wifi") from a
    translation string similarity cannot recover ("Escova de Limpeza" / "Scrub Brush").
    """
    words = set(_WORD.findall(normalize_name(entry_name)))
    return bool(words & set(_WORD.findall(normalize_name(candidate_name))))


def _slice(row: dict) -> str:
    generator = row.get("generator")
    if not generator:
        return row["source"]
    if generator["kind"] == "judge":
        return generator["style"]
    return "rules"


def _anchor(row: dict, gold_product: dict[int, int | None]) -> int:
    """The product a row is about, so every pair sharing an entry text lands in one half."""
    if row["source"] == "synthetic":
        return row["source_product_id"]
    if row["source"] == "file":
        expected = gold_product.get(row["entry_index"])
        return expected if expected is not None else row["group"]
    return min(int(row["entry"]["seller_product_id"]), row["group"])


def load_pairs(path: Path = PAIRS, gold_path: Path = GOLD) -> pd.DataFrame:
    """One row per labelled pair, with its comparison levels and name similarities."""
    gold = {row["entry_index"]: row["expected_product_id"] for row in read_jsonl(gold_path)}
    records = []
    for row in read_jsonl(path):
        entry, candidate = row["entry"], row["candidate"]
        features = pair_features(
            entry["name"], entry["brand"], entry["category"],
            candidate["name"], candidate["brand"], candidate["category"],
        )  # fmt: skip
        generator = row.get("generator") or {}
        records.append(
            {
                "pair_id": row["pair_id"],
                "source": row["source"],
                "split": row["split"],
                "group": row["group"],
                "anchor": _anchor(row, gold),
                "entry_key": f"{row['source']}:{row.get('entry_index', entry['seller_product_id'])}",  # noqa: E501
                "slice": _slice(row),
                "ops": tuple(generator.get("ops", ())),
                "y": int(row["label"] == "match"),
                "label": row["label"],
                "basis": row["basis"],
                "human_verified": bool(row.get("human_verified")),
                "cross_split": bool(row.get("cross_split")),
                "entry_name": entry["name"],
                "entry_brand": entry["brand"],
                "entry_category": entry["category"],
                "candidate_id": candidate["product_id"],
                "candidate_name": candidate["name"],
                "candidate_brand": candidate["brand"],
                "candidate_category": candidate["category"],
                "exact": normalize_name(entry["name"]) == normalize_name(candidate["name"])
                and not brands_conflict(entry["brand"], candidate["brand"]),
                "shares_word": shares_a_word(entry["name"], candidate["name"]),
                **features,
            }
        )
    frame = pd.DataFrame.from_records(records)
    # A Portuguese rewrite that shares no word with its product: no string feature can see it.
    frame["unrecoverable"] = (
        (frame["slice"] == "portuguese") & (frame["y"] == 1) & ~frame["shares_word"]
    )
    return frame


def assign_halves(frame: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Split valid products in two by product id: 'select' (model choice, thresholds), 'stress'.

    Rows outside valid keep their split name in `part`. Rows are assigned through their anchor
    product, so a synthetic rewrite and all its pairs stay in the same half.
    """
    valid_products = sorted(set(frame.loc[frame["split"] == "valid", "group"]))
    shuffled = valid_products[:]
    random.Random(seed).shuffle(shuffled)
    select = set(shuffled[: len(shuffled) // 2])
    frame = frame.copy()
    frame["part"] = frame["split"]
    in_valid = frame["split"] == "valid"
    frame.loc[in_valid, "part"] = [
        "select" if anchor in select else "stress" for anchor in frame.loc[in_valid, "anchor"]
    ]
    frame.attrs["select_products"] = select
    return frame


def load_gold(path: Path = GOLD) -> pd.DataFrame:
    return pd.DataFrame.from_records(read_jsonl(path))


def audit_agreement(path: Path = AUDIT) -> pd.DataFrame | None:
    """Judge-versus-human table from audit.csv, or None while nobody has filled it in."""
    with path.open(encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["human_label"].strip()]
    if not rows:
        return None
    frame = pd.DataFrame(rows)
    return pd.crosstab(frame["judge_label"], frame["human_label"].str.strip(), margins=True)


_QUOTE_CHARS = re.compile("[\"'`\u2018\u2019\u201c\u201d\u2032\u2033]")


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def variation_kind(entry_name: str, catalog_name: str | None) -> str:
    """How a real entry's name differs from its catalog product's name, as a readable label."""
    if catalog_name is None:
        return "no catalog product"
    if entry_name == catalog_name:
        return "identical"
    if normalize_name(entry_name) != normalize_name(catalog_name):
        return "different words (translation or cognate)"
    kinds = []
    if " ".join(entry_name.split()) != entry_name:
        kinds.append("extra or edge spaces")
    if _strip_accents(entry_name) != entry_name:
        kinds.append("accents")
    if _QUOTE_CHARS.findall(entry_name) != _QUOTE_CHARS.findall(catalog_name):
        kinds.append("quote or inch-mark style")
    cleaned = _QUOTE_CHARS.sub("", " ".join(_strip_accents(entry_name).split()))
    if (
        cleaned != _QUOTE_CHARS.sub("", catalog_name)
        and cleaned.casefold() == _QUOTE_CHARS.sub("", catalog_name).casefold()
    ):
        kinds.append("letter case")
    return " + ".join(kinds) or "other normalization"
