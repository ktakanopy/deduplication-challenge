"""The Portuguese names, the look-alike cases, and the code that runs the two large models.

- `build_cases` joins the Portuguese names Claude wrote (NAMES_FILES) to their
  catalog products, and writes portuguese_cases.jsonl. The balanced data takes some of them.
- `load_siblings` reads the 70 look-alike cases (judge/sibling_products.tsv), a test only.
- `embed`, `laya_scores` and `train_laya` run LaBSE and Laya for evaluation/balanced.py.

    uv sync --extra evaluation --extra language
    uv run python -m evaluation.portuguese build      # portuguese_cases.jsonl

Training and the importer read a pair the same way: both use catalog.matcher.pair_text.
"""

import csv
import json
import os
import random
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from catalog.matcher import QUESTION
from catalog.retrieval import LABSE
from evaluation import dataset, replay
from evaluation.pairs.build import SEED, assign_splits
from evaluation.pairs.candidates import Product as PairProduct

# Portuguese names written by Claude, oldest first: adding a file does not change the earlier rows.
NAMES_FILES = [
    dataset.LABELS / "judge" / "portuguese_extra.tsv",  # the first set
    dataset.LABELS / "judge" / "portuguese_more.tsv",  # more, written to double the balanced data
]
CASES = dataset.LABELS / "portuguese_cases.jsonl"
SIBLINGS = dataset.LABELS / "judge" / "sibling_products.tsv"
MODELS = dataset.ROOT / "models"

TOP_K = 5  # candidates per search, as in the importer
MISSING_BRAND = 0.25  # harder than the supplied file, where about 1% of entries have no brand
LAYA = ("convaiinnovations/laya-multilingual", "d271d5625fc09acfb6e28398584275fdbec9134f")


def build_cases() -> None:
    """Join the Portuguese names to their products, and leave the brand out of some."""
    products = {p.id: p for p in replay.catalog_products()}
    splits = assign_splits(
        [PairProduct(p.id, p.name, p.brand, p.category) for p in products.values()]
    )
    rows = []
    for path in NAMES_FILES:
        with path.open(encoding="utf-8") as stream:
            rows += sorted(
                csv.DictReader(stream, delimiter="\t"), key=lambda r: int(r["product_id"])
            )
    rng = random.Random(f"{SEED}-portuguese")
    with CASES.open("w", encoding="utf-8") as out:
        for row in rows:
            product = products[int(row["product_id"])]
            case = {
                "product_id": product.id,
                "name": row["name"],
                "brand": None if rng.random() < MISSING_BRAND else product.brand,
                "category": product.category,
                "catalog_name": product.name,
                "part": "tune" if splits[product.id] == "train" else "report",
                "written_by": "claude-opus-5-5",
            }
            out.write(json.dumps(case, ensure_ascii=False) + "\n")


def load_cases() -> pd.DataFrame:
    return pd.DataFrame(dataset.read_jsonl(CASES))


def load_siblings() -> pd.DataFrame:
    """The "iPhone 14 Pro" test: new products that look like one in the catalog.

    `number` and `word` rows are new products: any link is wrong. `same` rows are the catalog
    product written another way: they must link. Brand and category come from `product_id`.
    """
    products = {p.id: p for p in replay.catalog_products()}
    rows = pd.read_csv(SIBLINGS, sep="\t")
    rows["brand"] = [products[i].brand for i in rows["product_id"]]
    rows["category"] = [products[i].category for i in rows["product_id"]]
    rows["catalog_name"] = [products[i].name for i in rows["product_id"]]
    return rows


def embed(model: str, texts: Sequence[str]) -> np.ndarray:
    """LaBSE vectors of the texts, normalized, so a dot product is the cosine."""
    from sentence_transformers import SentenceTransformer

    if model != "LaBSE":
        raise ValueError(f"only LaBSE is used, got {model!r}")
    encoder = SentenceTransformer(LABSE[0], revision=LABSE[1])
    return encoder.encode(list(texts), normalize_embeddings=True, batch_size=64)


def laya_base() -> str:
    """The published model: a local copy named in LAYA_BASE, or the pinned download."""
    from huggingface_hub import snapshot_download

    return os.environ.get("LAYA_BASE") or snapshot_download(LAYA[0], revision=LAYA[1])


def laya_scores(model: str, texts: list[str]) -> list[float]:
    import laya

    agent = laya.load(model, compile=False)
    answers = agent.predict_batch(texts, QUESTION, batch_size=32, sort_by_length=True)
    return [float(a["answers"]["same"]["noul"]) for a in answers]


def train_laya(rows: list[tuple[str, bool]], output: Path) -> None:
    """Teach the published Laya with (pair text, same product?) rows."""
    from laya.train import TrainConfig
    from laya.train import finetune as train

    MODELS.mkdir(exist_ok=True)
    data = output.with_suffix(".jsonl")
    with data.open("w", encoding="utf-8") as out:
        for text, same in rows:
            record = {"state": text, "questions": QUESTION, "expected": {"same": same}}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    # The default loss pushed every answer to exactly 0 or 1, so no threshold could separate the
    # sure links from the doubtful ones. Cross-entropy with smoothed labels keeps them apart.
    config = TrainConfig(
        epochs=3,
        micro_batch=16,
        grad_accum=2,
        max_len=256,
        seed=SEED,
        loss="soft-ce",
        label_smoothing=0.1,
    )
    print(f"training Laya on {len(rows)} pairs ({sum(y for _, y in rows)} matches)", flush=True)
    train(str(data), laya_base(), str(output), config)


if __name__ == "__main__":
    {"build": build_cases}[sys.argv[1]]()
