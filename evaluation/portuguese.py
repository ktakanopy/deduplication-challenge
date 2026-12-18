"""Portuguese test: can local multilingual models match Portuguese entries to the English catalog?

The catalog is in English; only the sellers' entries are in Portuguese. This module scores the
test cases with every model and saves the result, so the notebook does not download any model.

    uv sync --extra evaluation --extra language
    uv run python -m evaluation.portuguese build      # portuguese_cases.jsonl
    uv run python -m evaluation.portuguese finetune   # trains Laya, writes models/laya-pairs
    uv run python -m evaluation.portuguese score      # portuguese_scores.csv

The importer can use LaBSE and Laya (--retriever labse --matcher laya); this module measures them.
Training and the importer read a pair the same way: both use catalog.matcher.pair_text.
"""

import csv
import json
import os
import random
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from catalog.consolidate import Catalog
from catalog.matcher import (
    QUESTION,
    brands_conflict,
    comparison_levels,
    load_matcher,
    match_probability,
    normalize_name,
    pair_text,
)
from catalog.retrieval import LABSE
from evaluation import dataset, metrics, replay
from evaluation.pairs.build import SEED, assign_splits
from evaluation.pairs.candidates import Product as PairProduct

NAMES = dataset.LABELS / "judge" / "portuguese_extra.tsv"
CASES = dataset.LABELS / "portuguese_cases.jsonl"
SIBLINGS = dataset.LABELS / "judge" / "sibling_products.tsv"
SCORES = dataset.LABELS / "portuguese_scores.csv"
TIMINGS = dataset.LABELS / "portuguese_timings.json"
MODELS = dataset.ROOT / "models"
LAYA_TUNED = MODELS / "laya-pairs"

TOP_K = 5
MISSING_BRAND = 0.25  # harder than the supplied file, where about 1% of entries have no brand

# name -> (Hugging Face id, pinned revision, prefix the model expects)
EMBEDDINGS = {
    "LaBSE": (*LABSE, ""),  # the importer's own copy of the name and revision
    "e5-small": (
        "intfloat/multilingual-e5-small",
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        "query: ",
    ),
    "MiniLM": (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
        "",
    ),
}
LAYA = ("convaiinnovations/laya-multilingual", "d271d5625fc09acfb6e28398584275fdbec9134f")


def build_cases() -> None:
    """Join the Portuguese names to their products, and leave the brand out of some."""
    products = {p.id: p for p in replay.catalog_products()}
    splits = assign_splits(
        [PairProduct(p.id, p.name, p.brand, p.category) for p in products.values()]
    )
    with NAMES.open(encoding="utf-8") as stream:
        rows = sorted(csv.DictReader(stream, delimiter="\t"), key=lambda r: int(r["product_id"]))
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
    from sentence_transformers import SentenceTransformer

    name, revision, prefix = EMBEDDINGS[model]
    encoder = SentenceTransformer(name, revision=revision)
    return encoder.encode([prefix + t for t in texts], normalize_embeddings=True, batch_size=64)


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


def finetune() -> None:
    """Teach Laya with the labelled pairs of the train group. No case below is among them."""
    products = {p.id: p for p in replay.catalog_products()}
    pairs = dataset.load_pairs()
    pairs = pairs[(pairs["split"] == "train") & ~pairs["cross_split"]]
    text = dataset.text_or_none
    rows = [
        (
            pair_text(
                r.entry_name,
                text(r.entry_brand),
                text(r.entry_category),
                products[r.candidate_id],
            ),
            bool(r.y),
        )
        for r in pairs.itertuples()
    ]
    train_laya(rows, LAYA_TUNED)


def test_entries() -> pd.DataFrame:
    """The new Portuguese cases, the English stress rewrites (does anything get worse?), and the
    sibling products. `group` says which is which."""
    cases = load_cases().rename(columns={"product_id": "expected_product_id"})
    cases["group"] = "portuguese"
    pairs = dataset.load_pairs()
    pairs = dataset.assign_halves(pairs[~pairs["cross_split"]])
    english = replay.synthetic_entries(pairs)
    english = english[(english["part"] == "stress") & (english["slice"] != "portuguese")]
    english = english.assign(group="english", part="report")
    siblings = load_siblings().rename(columns={"kind": "group"})
    siblings["part"] = "report"
    siblings["expected_product_id"] = siblings["product_id"].where(siblings["group"] == "same")
    columns = ["group", "part", "name", "brand", "category", "expected_product_id"]
    entries = pd.concat([cases[columns], english[columns], siblings[columns]], ignore_index=True)
    return entries.astype(object).where(entries.notna(), None)


def score() -> None:
    """One row per entry and candidate, with the rank and score of every model.

    Each ranking keeps one candidate more than TOP_K, so the notebook can hide the right product
    and still have TOP_K candidates left.
    """
    products = replay.catalog_products()
    by_id = {p.id: p for p in products}
    ids = np.array([p.id for p in products])
    matcher = load_matcher(dataset.ROOT / "artifacts" / "matcher.json")
    entries = test_entries()
    timings: dict[str, float] = {}

    def timed(name: str, count: int, run: Callable):
        started = time.perf_counter()
        result = run()
        timings[name] = round(1000 * (time.perf_counter() - started) / count, 2)
        print(f"{name}: {timings[name]} ms each", flush=True)
        return result

    catalog = Catalog(products)
    nearest = timed(
        "TF-IDF", len(entries), lambda: [catalog.nearest(n, TOP_K + 1) for n in entries["name"]]
    )
    ranks = {"TF-IDF": [[p.id for p in found] for found in nearest]}
    cosines = {}
    for model in EMBEDDINGS:
        texts = [*(p.name for p in products), *entries["name"]]
        vectors = timed(model, len(texts), lambda m=model, t=texts: embed(m, t))
        similarity = vectors[len(products) :] @ vectors[: len(products)].T
        cosines[model] = similarity
        order = np.argsort(-similarity, axis=1, kind="stable")[:, : TOP_K + 1]
        ranks[model] = [ids[row].tolist() for row in order]

    position = {p.id: i for i, p in enumerate(products)}
    rows = []
    for i, entry in enumerate(entries.itertuples()):
        candidates = sorted({c for found in ranks.values() for c in found[i]})
        for candidate in candidates:
            product = by_id[candidate]
            levels = comparison_levels(
                entry.name,
                entry.brand,
                entry.category,
                product.name,
                product.brand,
                product.category,
            )
            rows.append(
                {
                    "entry": i,
                    "group": entry.group,
                    "part": entry.part,
                    "name": entry.name,
                    "brand": entry.brand,
                    "category": entry.category,
                    "expected_product_id": entry.expected_product_id,
                    "candidate_id": candidate,
                    "candidate_name": product.name,
                    "exact": normalize_name(entry.name) == normalize_name(product.name),
                    "conflict": brands_conflict(entry.brand, product.brand)
                    or levels["numbers"] == "else",
                    "Splink": match_probability(entry, product, matcher),
                    **{
                        f"rank {m}": found[i].index(candidate) + 1
                        if candidate in found[i]
                        else None
                        for m, found in ranks.items()
                    },
                    **{m: float(s[i, position[candidate]]) for m, s in cosines.items()},
                }
            )
    frame = pd.DataFrame(rows)
    texts = [
        pair_text(r.name, r.brand, r.category, by_id[r.candidate_id])
        for r in frame.itertuples(index=False)
    ]
    frame["Laya"] = timed("Laya", len(texts), lambda: laya_scores(laya_base(), texts))
    if LAYA_TUNED.exists():
        frame["Laya tuned"] = timed(
            "Laya tuned", len(texts), lambda: laya_scores(str(LAYA_TUNED), texts)
        )
    frame.round(6).to_csv(SCORES, index=False)
    TIMINGS.write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")


def load_scores() -> pd.DataFrame:
    return pd.read_csv(SCORES)


def shortlist(scores: pd.DataFrame, searches: Sequence[str], hidden: bool = False) -> pd.DataFrame:
    """The TOP_K candidates of each search, joined. `hidden` removes the right product first."""
    is_true = scores["candidate_id"] == scores["expected_product_id"]
    keep = pd.Series(False, index=scores.index)
    for search in searches:
        rank = scores[f"rank {search}"]
        if hidden:  # candidates below the removed product move up one place
            true_rank = rank.where(is_true).groupby(scores["entry"]).transform("max")
            rank = rank - (rank > true_rank)
        keep |= rank <= TOP_K
    return scores[keep & ~is_true] if hidden else scores[keep]


def search_recall(scores: pd.DataFrame, searches: Sequence[str]) -> pd.Series:
    """Per entry: is the right product among the candidates?"""
    found = shortlist(scores, searches)
    hits = set(found.loc[found["candidate_id"] == found["expected_product_id"], "entry"])
    entries = sorted(scores["entry"].unique())
    return pd.Series([entry in hits for entry in entries], index=entries)


def decide(
    scores: pd.DataFrame,
    searches: Sequence[str],
    second: str | None = None,
    threshold: float = 1.0,
    hidden: bool = False,
    check: str | None = None,
    link: float = 0.5,
    new: float = 0.1728897834161975,
) -> pd.DataFrame:
    """One row per entry: today's decision, then an optional second opinion if nothing linked.

    The second opinion may only pick a candidate with no conflict in brand or numbers.
    `check` names a model that must agree (0.5 or more) before Splink links; if not, review.
    `hidden` also fits products that really are new: any link is then wrong.
    """
    candidates = shortlist(scores, searches, hidden)
    rows = []
    for entry, expected in scores.groupby("entry")["expected_product_id"].first().items():
        mine = candidates[candidates["entry"] == entry]
        exact = mine[mine["exact"] & ~mine["conflict"]]
        best = mine.nlargest(1, "Splink")
        chosen, by = None, ""
        if len(exact):
            chosen, by = exact.iloc[0], "name"
        elif len(best) and best["Splink"].iloc[0] >= link:
            if check is None or best[check].iloc[0] >= 0.5:
                chosen, by = best.iloc[0], "Splink"
        elif second:
            allowed = mine[~mine["conflict"]].nlargest(1, second)
            if len(allowed) and allowed[second].iloc[0] >= threshold:
                chosen, by = allowed.iloc[0], second
        if chosen is not None:
            right = not hidden and chosen["candidate_id"] == expected
            outcome = "correct link" if right else "wrong link"
        elif len(best) and best["Splink"].iloc[0] >= new:
            outcome = "review"
        else:
            outcome = "correct new" if hidden else "duplicate created"
        rows.append(
            {
                "entry": entry,
                "outcome": outcome,
                "by": by,
                "linked_to": None if chosen is None else chosen["candidate_name"],
            }
        )
    return pd.DataFrame(rows).set_index("entry")


def choose_threshold(
    scores: pd.DataFrame, searches: Sequence[str], second: str, precision: float = 0.99
) -> float:
    """The lowest threshold whose second-opinion links are right `precision` of the time.

    Measured on the entries given, once with the right product present and once hidden.
    """
    links = []
    for hidden in (False, True):
        first = decide(scores, searches, hidden=hidden)
        open_entries = first.index[~first["outcome"].str.endswith("link")]
        candidates = shortlist(scores, searches, hidden)
        candidates = candidates[candidates["entry"].isin(open_entries) & ~candidates["conflict"]]
        best = candidates.loc[candidates.groupby("entry")[second].idxmax()]
        right = (best["candidate_id"] == best["expected_product_id"]) & (not hidden)
        links.append(pd.DataFrame({"score": best[second], "right": right}))
    ranked = pd.concat(links).sort_values("score", ascending=False, ignore_index=True)
    share_right = ranked["right"].cumsum() / np.arange(1, len(ranked) + 1)
    last_of_tie = ranked["score"] != ranked["score"].shift(-1)
    good = ranked[(share_right >= precision) & last_of_tie]
    return float(good["score"].min()) if len(good) else float("inf")


def share(successes: int, total: int) -> str:
    low, high = metrics.clopper_pearson(successes, total)
    return f"{successes}/{total} = {successes / total:.1%} [{low:.1%}, {high:.1%}]"


if __name__ == "__main__":
    {"build": build_cases, "finetune": finetune, "score": score}[sys.argv[1]]()
