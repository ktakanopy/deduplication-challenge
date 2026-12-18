import gzip
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from catalog.demo import seed_catalog
from catalog.models import CatalogProduct, ProductText, SellerOffer


@dataclass(frozen=True, slots=True)
class WdcOffer:
    id: int
    cluster_id: int
    product: ProductText
    price_raw: str | None
    currency: str | None

    def to_catalog_product(self) -> CatalogProduct:
        return CatalogProduct(id=self.id, **self.product.model_dump())

    def to_seller_offer(self) -> SellerOffer:
        return SellerOffer(
            **self.product.model_dump(),
            seller_id=f"wdc-seller-{self.id}",
            source_offer_id=str(self.id),
            price_raw=self.price_raw,
            currency=self.currency,
        )


@dataclass(frozen=True, slots=True)
class WdcPair:
    left: WdcOffer
    right: WdcOffer
    label: int
    hard_negative: bool

    @property
    def key(self) -> tuple[int, int]:
        return min(self.left.id, self.right.id), max(self.left.id, self.right.id)


@dataclass(frozen=True, slots=True)
class WdcSplit:
    path: Path
    records: dict[int, WdcOffer]
    pairs: list[WdcPair]

    @property
    def pair_ids(self) -> set[tuple[int, int]]:
        return {pair.key for pair in self.pairs}

    @property
    def cluster_ids(self) -> set[int]:
        return {offer.cluster_id for offer in self.records.values()}

    def manifest(self) -> dict:
        with self.path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        return {
            "file": self.path.name,
            "sha256": digest,
            "pairs": len(self.pairs),
            "offers": len(self.records),
            "clusters": len(self.cluster_ids),
            "labels": dict(Counter(pair.label for pair in self.pairs)),
        }


def _record(row: dict, suffix: str) -> WdcOffer:
    return WdcOffer(
        id=int(row[f"id_{suffix}"]),
        cluster_id=int(row[f"cluster_id_{suffix}"]),
        product=ProductText(
            title=row[f"title_{suffix}"],
            brand=row.get(f"brand_{suffix}"),
            description=row.get(f"description_{suffix}"),
        ),
        price_raw=row.get(f"price_{suffix}"),
        currency=row.get(f"priceCurrency_{suffix}"),
    )


def read_wdc(path: Path) -> WdcSplit:
    read = gzip.open if path.suffix == ".gz" else open
    records: dict[int, WdcOffer] = {}
    pairs: list[WdcPair] = []
    with read(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                left, right = _record(row, "left"), _record(row, "right")
                label = row["label"]
                if label not in (0, 1) or label != int(left.cluster_id == right.cluster_id):
                    raise ValueError("label disagrees with cluster identity")
                for offer in (left, right):
                    if records.setdefault(offer.id, offer) != offer:
                        raise ValueError(f"offer {offer.id} has inconsistent source fields")
                pairs.append(WdcPair(left, right, label, bool(row.get("is_hard_negative", False))))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path.name}:{line_number}: {error}") from error
    if not pairs:
        raise ValueError(f"{path.name} contains no labeled pairs")
    return WdcSplit(path, records, pairs)


def development_splits(data: Path, size: str) -> tuple[WdcSplit, WdcSplit]:
    if size not in {"small", "medium", "large"}:
        raise ValueError("Development size must be small, medium, or large")
    train, validation = (
        read_wdc(data / f"wdcproducts80cc20rnd000un_{role}_{size}.json.gz")
        for role in ("train", "valid")
    )
    if train.records.keys() & validation.records.keys():
        raise ValueError("Training and validation share source offer IDs")
    return train, validation


def test_split(data: Path, unseen: int) -> WdcSplit:
    if unseen not in {0, 50, 100}:
        raise ValueError("Unseen scenario must be 0, 50, or 100")
    return read_wdc(data / f"wdcproducts80cc20rnd{unseen:03}un_gs.json.gz")


def _overlap(test: WdcSplit, *consumed: WdcSplit) -> dict[str, int]:
    return {
        "pairs": len(test.pair_ids & set.union(*(split.pair_ids for split in consumed))),
        "offers": len(test.records.keys() & set.union(*(set(split.records) for split in consumed))),
        "clusters": len(test.cluster_ids & set.union(*(split.cluster_ids for split in consumed))),
    }


def audit_splits(data: Path, size: str) -> dict:
    train, validation = development_splits(data, size)
    tests = {}
    for unseen in (0, 50, 100):
        split = test_split(data, unseen)
        tests[str(unseen)] = {
            **split.manifest(),
            "overlap_train": _overlap(split, train),
            "overlap_development": _overlap(split, train, validation),
        }
    return {
        "development_set": size,
        "train": train.manifest(),
        "validation": validation.manifest(),
        "tests": tests,
    }


def filtered_test(test: WdcSplit, *consumed: WdcSplit) -> WdcSplit:
    consumed_ids = set.union(*(set(split.records) for split in consumed))
    pairs = [
        pair
        for pair in test.pairs
        if pair.left.id not in consumed_ids and pair.right.id not in consumed_ids
    ]
    records = {offer.id: offer for pair in pairs for offer in (pair.left, pair.right)}
    if not pairs:
        raise ValueError("No test pairs remain after removing development offer overlap")
    return WdcSplit(test.path, records, pairs)


def sample_pairs(split: WdcSplit, limit: int | None, seed: int) -> list[WdcPair]:
    pairs = split.pairs
    if limit is not None and len(pairs) > limit:
        pairs = random.Random(seed).sample(pairs, limit)
    if {pair.label for pair in pairs} != {0, 1}:
        raise ValueError("Pair sample requires both positive and negative labels")
    return pairs


def write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def make_philips_replay(data: Path, db: Path, offers_path: Path) -> dict:
    split = test_split(data, 100)
    ids = (71884441, 35317298, 90886706)
    seed, matched, distinct = (split.records[offer_id] for offer_id in ids)
    labels = {pair.key: pair.label for pair in split.pairs}
    if (labels[tuple(sorted(ids[:2]))], labels[tuple(sorted((ids[0], ids[2])))]) != (1, 0):
        raise ValueError("Philips fixture labels disagree with the expected replay")
    if db.resolve() == offers_path.resolve():
        raise ValueError("Philips catalog and offer file must be distinct")
    if db.exists() or offers_path.exists():
        raise FileExistsError("Philips replay requires new catalog and offer files")
    with offers_path.open("x", encoding="utf-8") as stream:
        try:
            for offer in (matched, distinct, distinct):
                stream.write(offer.to_seller_offer().model_dump_json(exclude_none=True) + "\n")
            stream.flush()
            seed_catalog(
                db, [seed.to_catalog_product()], [(seed.id, seed.to_seller_offer().seller_id)]
            )
        except Exception:
            offers_path.unlink()
            raise
    return {
        "source": split.manifest(),
        "synthetic_sellers": True,
        "seed_offer_id": seed.id,
        "incoming_offer_ids": [matched.id, distinct.id, distinct.id],
        "expected_actions": ["LINKED_EXISTING", "CREATED", "ALREADY_LINKED"],
    }
