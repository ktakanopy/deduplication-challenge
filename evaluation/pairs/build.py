"""Build the unlabelled pairs, the product split and the judge batches.

Everything here is a deterministic function of the two input files, the seed and the
judge-written rewrites file, so ``python -m evaluation.pairs build`` reproduces
``pairs_unlabelled.jsonl`` byte for byte.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from .candidates import CandidateIndex, Product, load_catalog, load_entries
from .synthetic import load_judge_rewrites, rule_rewrites

SEED = 20261219
FILE_TOP_K = 5
NEIGHBOURS = 3
SYNTHETIC_PRODUCTS = 500
SYNTHETIC_NEGATIVES = 2
BATCH_SIZE = 200
SPLIT_FRACTIONS = (("train", 0.6), ("valid", 0.2), ("test", 0.2))
REWRITE_STYLES = ("word_order", "abbreviation", "portuguese")

PAIRS_DIR = Path(__file__).resolve().parent
DATA_DIR = PAIRS_DIR.parent / "data"
JUDGE_DIR = DATA_DIR / "judge"
UNLABELLED = DATA_DIR / "pairs_unlabelled.jsonl"
JUDGE_REWRITES = DATA_DIR / "judge_rewrites.jsonl"
REWRITE_REQUEST = JUDGE_DIR / "rewrite_request.tsv"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def assign_splits(products: list[Product], seed: int = SEED) -> dict[int, str]:
    """Seeded 60/20/20 assignment of every catalog product id."""
    ids = sorted(p.product_id for p in products)
    random.Random(f"{seed}-split").shuffle(ids)
    splits: dict[int, str] = {}
    start = 0
    for i, (name, fraction) in enumerate(SPLIT_FRACTIONS):
        end = len(ids) if i == len(SPLIT_FRACTIONS) - 1 else start + round(fraction * len(ids))
        for pid in ids[start:end]:
            splits[pid] = name
        start = end
    return splits


def _pair(pair_id, source, group, splits, entry, candidate, **extra) -> dict:
    row = {
        "pair_id": pair_id,
        "source": source,
        "split": splits[group],
        "group": group,
        "entry": entry,
        "candidate": candidate.record(),
    }
    row.update(extra)
    row.setdefault("label", None)
    row.setdefault("rationale", None)
    row.update(
        {
            "judge_label": None,
            "judge_model": None,
            "prompt_sha256": None,
            "human_label": None,
            "human_verified": False,
        }
    )
    return row


def file_pairs(index: CandidateIndex, entries: list[dict], splits: dict[int, str]) -> list[dict]:
    """Every entry against its top 5 candidates. The group is the candidate's id here;
    after labelling, a positive keeps it because the candidate is the true product."""
    rows = []
    for i, entry in enumerate(entries):
        for rank, (pid, score) in enumerate(index.top_k(entry["name"], FILE_TOP_K), start=1):
            rows.append(
                _pair(
                    f"file-{i:04d}-{pid:04d}",
                    "file",
                    pid,
                    splits,
                    entry,
                    index.by_id[pid],
                    entry_index=i,
                    retrieval_rank=rank,
                    retrieval_score=score,
                    basis="judge",
                )
            )
    return rows


def _catalog_entry(product: Product) -> dict:
    return {
        "seller_name": "catalog",
        "seller_product_id": str(product.product_id),
        "name": product.name,
        "brand": product.brand,
        "category": product.category,
    }


def neighbour_pairs(index: CandidateIndex, splits: dict[int, str]) -> list[dict]:
    """Each product against its 3 nearest others, symmetric pairs deduplicated.

    The nearest neighbour goes to the judge; neighbours 2 and 3 are ``different`` by
    construction (the catalog has no duplicate names). A pair that is some product's
    nearest neighbour is judged even if it is another product's 2nd or 3rd."""
    nearest: dict[frozenset, tuple[int, int, int, float]] = {}
    for product in index.products:
        for rank, (pid, score) in enumerate(index.neighbours(product.product_id, NEIGHBOURS), 1):
            key = frozenset((product.product_id, pid))
            current = nearest.get(key)
            if current is None or rank < current[2]:
                nearest[key] = (product.product_id, pid, rank, score)
    rows = []
    for anchor, pid, rank, score in sorted(
        nearest.values(), key=lambda v: (min(v[:2]), max(v[:2]))
    ):
        a, b = sorted((anchor, pid))
        extra = {
            "retrieval_rank": rank,
            "retrieval_score": score,
            # The anchor product's own split; when it differs from ``split`` the anchor's
            # text sits in a row of another split. Part 3 may drop these rows.
            "cross_split": splits[a] != splits[b],
        }
        if rank == 1:
            extra["basis"] = "judge"
        else:
            extra.update(
                basis="construction",
                label="different",
                rationale="Catalog products with distinct names (neighbour rank 2-3).",
            )
        rows.append(
            _pair(
                f"nbr-{a:04d}-{b:04d}",
                "catalog_neighbor",
                b,
                splits,
                _catalog_entry(index.by_id[a]),
                index.by_id[b],
                **extra,
            )
        )
    return rows


def synthetic_sample(products: list[Product], splits: dict[int, str]) -> list[Product]:
    """500 products drawn from train and valid only, so no synthetic row touches test."""
    pool = [p for p in products if splits[p.product_id] != "test"]
    sample = random.Random(f"{SEED}-synthetic").sample(pool, SYNTHETIC_PRODUCTS)
    return sorted(sample, key=lambda p: p.product_id)


def rewrite_styles(sample: list[Product]) -> dict[int, str]:
    ids = [p.product_id for p in sample]
    styles = [REWRITE_STYLES[i % len(REWRITE_STYLES)] for i in range(len(ids))]
    random.Random(f"{SEED}-styles").shuffle(styles)
    return dict(zip(ids, styles))


def synthetic_pairs(
    index: CandidateIndex, splits: dict[int, str], sample: list[Product], rewrites: dict[int, dict]
) -> list[dict]:
    rows = []
    for product in sample:
        # Negatives come from the source product's own split, so every synthetic row
        # (match or not) stays inside one split and no product text crosses splits.
        own_split = splits[product.product_id]
        negatives = [
            pid for pid, _ in index.neighbours(product.product_id, 50) if splits[pid] == own_split
        ][:SYNTHETIC_NEGATIVES]
        variants = [
            (f"r{k}", item["record"], {"kind": "rules", "ops": item["ops"]})
            for k, item in enumerate(rule_rewrites(product, SEED), start=1)
        ]
        if product.product_id in rewrites:
            rw = rewrites[product.product_id]
            variants.append(
                (
                    "j1",
                    {"name": rw["name"], "brand": product.brand, "category": product.category},
                    {
                        "kind": "judge",
                        "style": rw["style"],
                        "model": rw["judge_model"],
                        "prompt_sha256": rw["prompt_sha256"],
                    },
                )
            )
        for tag, record, generator in variants:
            entry = {
                "seller_name": "synthetic",
                "seller_product_id": f"syn-{product.product_id:04d}-{tag}",
                **record,
            }
            for pid, label in [(product.product_id, "match")] + [
                (n, "different") for n in negatives
            ]:
                rationale = (
                    "Rewrite of this catalog product."
                    if label == "match"
                    else "Rewrite of a different catalog product (a near neighbour)."
                )
                rows.append(
                    _pair(
                        f"syn-{product.product_id:04d}-{tag}-{pid:04d}",
                        "synthetic",
                        pid,
                        splits,
                        entry,
                        index.by_id[pid],
                        source_product_id=product.product_id,
                        generator=generator,
                        basis="construction",
                        label=label,
                        rationale=rationale,
                    )
                )
    return rows


def batch_line(row: dict) -> str:
    """What the judge reads: both records, no score, no rank."""
    e, c = row["entry"], row["candidate"]

    def fmt(name, brand, category):
        return f"{json.dumps(name, ensure_ascii=False)} | {brand or '-'} | {category or '-'}"

    entry = fmt(e["name"], e["brand"], e["category"])
    candidate = fmt(c["name"], c["brand"], c["category"])
    return f"{row['pair_id']}\tE: {entry}\tC: {candidate}"


def write_batches(rows: list[dict]) -> list[Path]:
    judged = sorted((r for r in rows if r["basis"] == "judge"), key=lambda r: r["pair_id"])
    n_batches = max(1, math.ceil(len(judged) / BATCH_SIZE))
    size = math.ceil(len(judged) / n_batches)
    JUDGE_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for b in range(n_batches):
        chunk = judged[b * size : (b + 1) * size]
        path = JUDGE_DIR / f"batch_{b + 1:02d}.tsv"
        header = "pair_id\tE: entry name | brand | category\tC: candidate name | brand | category\n"
        path.write_text(header + "".join(batch_line(r) + "\n" for r in chunk), encoding="utf-8")
        paths.append(path)
    return paths


def write_rewrite_request(sample: list[Product], styles: dict[int, str]) -> None:
    lines = ["product_id\tstyle\tname\tbrand\tcategory"]
    for p in sample:
        brand, category = p.brand or "-", p.category or "-"
        fields = [str(p.product_id), styles[p.product_id], p.name, brand, category]
        lines.append("\t".join(fields))
    REWRITE_REQUEST.parent.mkdir(parents=True, exist_ok=True)
    REWRITE_REQUEST.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build() -> list[dict]:
    products = load_catalog()
    entries = load_entries()
    index = CandidateIndex(products)
    splits = assign_splits(products)
    sample = synthetic_sample(products, splits)
    rewrites = load_judge_rewrites(JUDGE_REWRITES)
    rows = (
        file_pairs(index, entries, splits)
        + neighbour_pairs(index, splits)
        + synthetic_pairs(index, splits, sample, rewrites)
    )
    write_jsonl(UNLABELLED, rows)
    batches = write_batches(rows)
    write_rewrite_request(sample, rewrite_styles(sample))
    by_source: dict[str, int] = {}
    for r in rows:
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1
    judged = sum(r["basis"] == "judge" for r in rows)
    print(f"wrote {len(rows)} pairs to {UNLABELLED.relative_to(PAIRS_DIR.parents[1])}: {by_source}")
    judge_dir = JUDGE_DIR.relative_to(PAIRS_DIR.parents[1])
    print(f"{judged} pairs to judge in {len(batches)} batches under {judge_dir}")
    print(f"judge rewrites loaded: {len(rewrites)} of {len(sample)} sampled products")
    return rows
