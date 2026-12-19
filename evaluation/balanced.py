"""The balanced dataset: the same number of pairs for every level of difficulty.

The first dataset (pairs.jsonl) is mostly easy, and has no pair like "iPhone 14 Pro" against
"iPhone 15 Pro". This one adds hard pairs written by hand (HARD_FILES, portuguese_cases.jsonl) and
pairs made by code (generated_pairs), then takes the same amount of each level, in train, valid and
test. Products are split as before, so no product is in two parts.

    uv sync --extra evaluation --extra language
    uv run python -m evaluation.balanced build      # balanced_pairs.jsonl
    uv run python -m evaluation.balanced finetune   # trains Laya on it, writes models/laya-balanced
    uv run python -m evaluation.balanced score      # balanced_candidates.csv, balanced_laya.csv

Splink is trained, and both limits are chosen, in evaluation/training.qmd. The importer's Laya
matcher reads models/laya-balanced (artifacts/laya.json).
"""

import json
import random
import sys

import numpy as np
import pandas as pd

from catalog.consolidate import Catalog
from catalog.db import Product
from catalog.matcher import (
    SplinkMatcher,
    brands_conflict,
    comparison_levels,
    match_probability,
    normalize_name,
    pair_text,
)
from evaluation import dataset, portuguese, replay
from evaluation.pairs.build import assign_splits
from evaluation.pairs.candidates import Product as PairProduct

# Hand-written hard pairs, oldest first. Lines are read in this order, so adding a file does not
# change how the earlier ones are drawn.
HARD_FILES = [
    dataset.LABELS / "judge" / "hard_pairs.txt",  # the first set
    dataset.LABELS / "judge" / "hard_pairs_more.txt",  # more, written to double the balanced data
]
PAIRS = dataset.LABELS / "balanced_pairs.jsonl"
CANDIDATES = dataset.LABELS / "balanced_candidates.csv"
LAYA_SCORES = dataset.LABELS / "balanced_laya.csv"
LAYA = portuguese.MODELS / "laya-balanced"

LEVELS = (
    "match 1: same name",
    "match 2: written another way",
    "match 3: in Portuguese",
    "different 1: nothing similar",
    "different 2: same brand or similar name",
    "different 3: another number",
    "different 4: another word",
)
NEW_PRODUCT = LEVELS[5:]  # the entry is a product the catalog does not have
PER_LEVEL = {"train": 300, "valid": 100, "test": 100}  # at most; some levels have a few less
MISSING_BRAND = 0.15
WRONG_LINK_COST = 5  # one wrong link is as bad as five missed links: a choice, not a measurement


def read_hard_pairs(products: dict) -> list[tuple[str, int, str, str]]:
    """(section, product id, entry name, file name) for every line of the hard-pair files."""
    rows = []
    for path in HARD_FILES:
        rows += [(*row, path.name) for row in _read_hard_file(path, products)]
    return rows


def _read_hard_file(path, products: dict) -> list[tuple[str, int, str]]:
    rows, section = [], ""
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            section = line.strip("[]")
        elif section == "same":
            product_id, name = line.split(" = ", 1)
            rows.append((section, int(product_id), name))
        else:
            product_id, change = line.split(": ", 1)
            original = products[int(product_id)].name
            if change.startswith("+ "):
                names = [f"{original} {change[2:]}"]
            else:
                old, new = change.split(" > ")
                if old not in original:
                    raise ValueError(f"{old!r} is not in {original!r}")
                names = [original.replace(old, n.strip(), 1) for n in new.split("|")]
            rows += [(section, int(product_id), name) for name in names]
    return rows


def vary(name: str, rng: random.Random) -> str:
    """Write a new product's name as a seller might, so that its style does not give it away."""
    words = name.split()
    return rng.choice([name, name.lower(), " ".join(words[1:] + words[:1]), "  ".join(words)])


def all_pairs() -> pd.DataFrame:
    """Every pair available for each level, before taking the same amount of each."""
    products = {p.id: p for p in replay.catalog_products()}
    splits = assign_splits(
        [PairProduct(p.id, p.name, p.brand, p.category) for p in products.values()]
    )
    reserved = set(portuguese.load_siblings()["product_id"])  # the 70 cases stay a test only
    rng = random.Random(f"{dataset.SEED}-balanced")
    rows = []

    def add(level, name, brand, category, product_id, source):
        rows.append((splits[product_id], level, name, brand, category, product_id, source))

    old = dataset.load_pairs()
    for r in old[~old["cross_split"]].itertuples():
        if r.y:
            if r.slice == "portuguese":
                level = LEVELS[2]
            elif r.exact:
                level = LEVELS[0]
            else:
                level = LEVELS[1]
        else:
            alike = r.level_brand == "exact" or r.level_name != "else"
            level = LEVELS[4] if alike else LEVELS[3]
        brand, category = (
            dataset.text_or_none(r.entry_brand),
            dataset.text_or_none(r.entry_category),
        )
        add(level, r.entry_name, brand, category, r.candidate_id, "pairs.jsonl")

    for r in portuguese.load_cases().itertuples():
        brand = dataset.text_or_none(r.brand)
        category = dataset.text_or_none(r.category)
        add(LEVELS[2], r.name, brand, category, r.product_id, "portuguese_cases.jsonl")

    catalog_names = {normalize_name(p.name) for p in products.values()}
    for section, product_id, name, source in read_hard_pairs(products):
        product = products[product_id]
        if section != "same" and normalize_name(name) in catalog_names:
            raise ValueError(f"{name!r} is in the catalog, so it is not a new product")
        level = {"same": LEVELS[1], "number": LEVELS[5], "word": LEVELS[6]}[section]
        brand = None if rng.random() < MISSING_BRAND else product.brand
        name = name if section == "same" else vary(name, rng)
        add(level, name, brand, product.category, product_id, source)

    for level, name, brand, category, product_id, source in generated_pairs(products, splits):
        add(level, name, brand, category, product_id, source)

    columns = ["split", "level", "name", "brand", "category", "candidate_id", "source"]
    frame = pd.DataFrame(rows, columns=columns)
    frame = frame[~frame["candidate_id"].isin(reserved)]
    return frame.drop_duplicates(["name", "brand", "candidate_id"])


GENERATED = {"pairs.jsonl", "catalog_pairs", "same_name_rewrites"}  # made by code, not by hand


def generated_pairs(products: dict, splits: dict) -> list[tuple]:
    """Pairs whose label is known from how they are made, for the levels that need no writing.

    - catalog_pairs: a catalog product against another catalog product of the same part. The
      catalog has no duplicates, so they are always different. "Same brand or similar name" when
      the brand agrees or the names are alike (as the matcher compares them), else "nothing
      similar". Each product is paired with its 4 nearest names and 1 random product.
    - same_name_rewrites: a catalog name written with extra spaces or another letter case. After
      cleaning it is the same name, so it is the same product.
    """
    rng = random.Random(f"{dataset.SEED}-generated")
    rows = []
    by_split: dict[str, list] = {}
    for product in products.values():
        by_split.setdefault(splits[product.id], []).append(product)
    for members in by_split.values():
        catalog = Catalog(members)
        for product in members:
            others = [p for p in catalog.nearest(product.name, 5) if p.id != product.id][:4]
            others.append(rng.choice([p for p in members if p.id != product.id]))
            for other in others:
                levels = comparison_levels(
                    product.name,
                    product.brand,
                    product.category,
                    other.name,
                    other.brand,
                    other.category,
                )
                alike = levels["brand"] == "exact" or levels["name"] != "else"
                level = LEVELS[4] if alike else LEVELS[3]
                rows.append(
                    (
                        level,
                        product.name,
                        product.brand,
                        product.category,
                        other.id,
                        "catalog_pairs",
                    )
                )
            words = product.name.split()
            rewrite = rng.choice(
                [product.name.lower(), "  ".join(words), f" {product.name} ", product.name.upper()]
            )
            if normalize_name(rewrite) == normalize_name(product.name):
                rows.append(
                    (
                        LEVELS[0],
                        rewrite,
                        product.brand,
                        product.category,
                        product.id,
                        "same_name_rewrites",
                    )
                )
    return rows


def build() -> None:
    """Take the same amount of each level. Hand-written pairs come first, then a random sample."""
    frame = all_pairs().sample(frac=1, random_state=dataset.SEED)
    frame = frame.sort_values("source", key=lambda s: s.isin(GENERATED), kind="stable")
    parts = [rows.head(PER_LEVEL[split]) for (split, _), rows in frame.groupby(["split", "level"])]
    chosen = pd.concat(parts).sort_values(["split", "level", "candidate_id", "name"])
    chosen = chosen.astype(object).where(chosen.notna(), None)
    with PAIRS.open("w", encoding="utf-8") as out:
        for row in chosen.to_dict(orient="records"):
            row["y"] = int(row["level"].startswith("match"))
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def same_name(name: str, brand: str | None, product: Product) -> bool:
    """The importer's first step: equal names after cleaning, and no conflict of brand."""
    return normalize_name(name) == normalize_name(product.name) and not brands_conflict(
        brand, product.brand
    )


def load_pairs() -> pd.DataFrame:
    """One row per pair, with the columns `fit.fit_splink` needs."""
    products = {p.id: p for p in replay.catalog_products()}
    frame = pd.DataFrame(dataset.read_jsonl(PAIRS))
    for field in ("name", "brand", "category"):
        frame[f"entry_{field}"] = frame[field]
        frame[f"candidate_{field}"] = [getattr(products[i], field) for i in frame["candidate_id"]]
    frame["exact"] = [
        same_name(r.name, dataset.text_or_none(r.brand), products[r.candidate_id])
        for r in frame.itertuples(index=False)
    ]
    frame["shares_word"] = [
        dataset.shares_a_word(r.name, r.candidate_name) for r in frame.itertuples(index=False)
    ]
    return frame.drop(columns=["name", "brand", "category"])


def pair_texts(frame: pd.DataFrame) -> list[str]:
    products = {p.id: p for p in replay.catalog_products()}
    text = dataset.text_or_none
    return [
        pair_text(
            r.entry_name, text(r.entry_brand), text(r.entry_category), products[r.candidate_id]
        )
        for r in frame.itertuples()
    ]


def finetune() -> None:
    train = load_pairs()
    train = train[train["split"] == "train"]
    portuguese.train_laya(list(zip(pair_texts(train), train["y"].astype(bool))), LAYA)


SEARCH_DEPTH = 10  # candidates kept per search, to measure recall at 1, 5 and 10
LOOK_ALIKE_LEVEL = {"number": LEVELS[5], "word": LEVELS[6], "same": LEVELS[1]}


def test_entries() -> pd.DataFrame:
    """The entries to decide, each with its part (valid or test) and its group.

    - balanced: the valid and test pairs whose right answer is known, the same product or a new
      one. Levels "different 1" and "different 2" have no such answer, so they are left out.
    - look-alike: the 70 hand-written cases, all in test. Each one counts in the level it belongs
      to: another number, another word, or the same product written another way.
    - portuguese: Portuguese names whose product is in test, and that the balanced sample left
      out. Names of train or valid products are not used: Laya learned from those products, and
      the limits were chosen on them.
    """
    pairs = load_pairs()
    known = pairs[
        (pairs["split"] != "train") & ((pairs["y"] == 1) | pairs["level"].isin(NEW_PRODUCT))
    ]
    known = known.rename(columns={"split": "part"}).assign(group="balanced")

    looks = portuguese.load_siblings().rename(
        columns={"name": "entry_name", "brand": "entry_brand", "category": "entry_category"}
    )
    looks["level"] = looks["kind"].map(LOOK_ALIKE_LEVEL)
    looks = looks.assign(part="test", group="look-alike", candidate_id=looks["product_id"])
    looks["y"] = (looks["kind"] == "same").astype(int)

    products = replay.catalog_products()
    splits = assign_splits([PairProduct(p.id, p.name, p.brand, p.category) for p in products])
    reserved = set(looks["product_id"])
    used = set(zip(pairs["entry_name"], pairs["candidate_id"]))
    names = portuguese.load_cases()
    names = names[
        (names["product_id"].map(splits) == "test")
        & ~names["product_id"].isin(reserved)
        & ~pd.Series(list(zip(names["name"], names["product_id"])), index=names.index).isin(used)
    ]
    names = names.rename(
        columns={"name": "entry_name", "brand": "entry_brand", "category": "entry_category"}
    ).assign(part="test", group="portuguese", level=LEVELS[2], y=1)
    names["candidate_id"] = names["product_id"]

    columns = [
        "part",
        "group",
        "level",
        "entry_name",
        "entry_brand",
        "entry_category",
        "candidate_id",
        "y",
    ]
    entries = pd.concat([known[columns], looks[columns], names[columns]], ignore_index=True)
    entries["expected_product_id"] = entries["candidate_id"].where(entries["y"] == 1)
    return entries.drop(columns=["candidate_id", "y"])


def score() -> None:
    """Find the candidates of every entry with both searches, and ask Laya about each one.

    Each search keeps its 10 best candidates with their rank, so recall can be measured at 1, 5
    and 10. The importer reads 5, so Laya scores only the candidates in either top 5.
    """
    products = replay.catalog_products()
    entries = test_entries()
    names = entries["entry_name"].tolist()
    catalog = Catalog(products)
    found = {"TF-IDF": [[p.id for p in catalog.nearest(n, SEARCH_DEPTH)] for n in names]}
    vectors = portuguese.embed("LaBSE", [*(p.name for p in products), *names])
    similarity = vectors[len(products) :] @ vectors[: len(products)].T
    order = np.argsort(-similarity, axis=1, kind="stable")[:, :SEARCH_DEPTH]
    found["LaBSE"] = [[products[i].id for i in row] for row in order]
    by_id = {p.id: p for p in products}
    rows = []
    for i, entry in enumerate(entries.to_dict(orient="records")):
        ranks = {s: {c: r + 1 for r, c in enumerate(found[s][i])} for s in found}
        for candidate in sorted({*found["TF-IDF"][i], *found["LaBSE"][i]}):
            row = {
                "entry": i,
                **entry,
                "candidate_id": candidate,
                "candidate_name": by_id[candidate].name,
                "exact": same_name(
                    entry["entry_name"],
                    dataset.text_or_none(entry["entry_brand"]),
                    by_id[candidate],
                ),
            }
            for search in found:
                rank = ranks[search].get(candidate)
                row[f"rank {search}"] = rank
                row[f"in {search}"] = rank is not None and rank <= portuguese.TOP_K
            rows.append(row)
    frame = pd.DataFrame(rows)
    read = frame["in TF-IDF"] | frame["in LaBSE"]
    frame.loc[read, "Laya"] = portuguese.laya_scores(str(LAYA), pair_texts(frame[read]))
    frame.round(6).to_csv(CANDIDATES, index=False)
    pairs = load_pairs()
    laya = portuguese.laya_scores(str(LAYA), pair_texts(pairs))
    pd.DataFrame({"Laya": laya}).round(6).to_csv(LAYA_SCORES, index=False)
    print(f"{len(entries)} entries, {len(frame)} candidates, {len(pairs)} pairs")


def splink_scores(frame: pd.DataFrame, matcher: SplinkMatcher) -> list[float]:
    """The importer's own formula, for pairs or candidates."""
    products = {p.id: p for p in replay.catalog_products()}
    text = dataset.text_or_none
    return [
        match_probability(
            Product(0, r.entry_name, text(r.entry_brand), text(r.entry_category)),
            products[r.candidate_id],
            matcher,
        )
        for r in frame.itertuples()
    ]


def best_candidates(
    candidates: pd.DataFrame, searches: list[str], column: str, check: str | None = None
) -> pd.DataFrame:
    """One row per entry: the candidate with the highest score, and whether it is the right one.

    An equal name scores 1, as in the importer. With `check`, a second model that gives less than
    0.5 to the best candidate stops the link.
    """
    first = candidates.groupby("entry")[["part", "level", "entry_name"]].first()
    kept = candidates[candidates[[f"in {s}" for s in searches]].any(axis=1)].copy()
    kept["score"] = kept[column].where(~kept["exact"], 1.0)
    best = kept.loc[kept.groupby("entry")["score"].idxmax()].set_index("entry")
    if check:
        best.loc[~best["exact"] & (best[check] < 0.5), "score"] = 0.0
    first["score"] = best["score"].reindex(first.index).fillna(0.0)
    first["linked_to"] = best["candidate_name"].reindex(first.index)
    right = best["candidate_id"] == best["expected_product_id"]
    first["right"] = right.reindex(first.index, fill_value=False)
    first["new"] = candidates.groupby("entry")["expected_product_id"].first().isna()
    return first


def outcomes(best: pd.DataFrame, threshold: float) -> pd.Series:
    """What each entry gets. "not linked" is right for a new product, and a miss for a known one."""
    linked = best["score"] >= threshold
    return pd.Series(
        np.select(
            [linked & best["right"], linked, best["new"]],
            ["correct link", "wrong link", "correct new"],
            "missed",
        ),
        index=best.index,
    )


def choose_threshold(best: pd.DataFrame) -> float:
    """The threshold with the lowest cost on the entries given. Ties go to the higher one."""

    def cost(threshold: float) -> int:
        made = outcomes(best, threshold)
        return WRONG_LINK_COST * (made == "wrong link").sum() + (made == "missed").sum()

    options = sorted({s for s in best["score"] if s > 0}, reverse=True)
    return min(options, key=cost)


if __name__ == "__main__":
    {"build": build, "finetune": finetune, "score": score}[sys.argv[1]]()
