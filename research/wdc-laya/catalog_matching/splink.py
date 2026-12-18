import hashlib
import json
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path

from catalog.matching.normalization import normalize_text, variant_evidence
from catalog.models import CandidateScore, CatalogProduct, ProductText

FEATURE_VERSION = 1
LAYA_FEATURE_VERSION = 2


def splink_record(product: ProductText, record_id: int) -> dict:
    brand = normalize_text(product.brand)
    evidence = variant_evidence(product, legacy=True)
    return _record(product, record_id, brand, evidence.model, evidence.capacity_gb)


def _record(
    product: ProductText,
    record_id: int,
    brand: str,
    model: str | None,
    capacity: str | None,
    *,
    compact_model: bool = False,
) -> dict:
    model_words = normalize_text(model).split()
    ignored = set(model_words) | set(brand.split())
    if capacity is not None:
        ignored.add(capacity + "gb")
    residual = " ".join(
        token for token in normalize_text(product.title).split() if token not in ignored
    )
    return {
        "unique_id": record_id,
        "brand": brand or None,
        "model_number": ("".join(model_words) or None) if compact_model else model,
        "residual_title": residual or None,
        "capacity": capacity,
    }


def laya_feature_fingerprint(checkpoint: Path) -> str:
    files = [
        checkpoint / name
        for name in (
            "entity-verifier.json",
            "model.safetensors",
            "rl_agent_config.json",
        )
    ]
    for directory in ("encoder", "tokenizer"):
        files.extend(path for path in (checkpoint / directory).rglob("*") if path.is_file())
    hashes = {}
    for path in sorted(files):
        with path.open("rb") as stream:
            hashes[path.relative_to(checkpoint).as_posix()] = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest()


class LayaRecords:
    def __init__(self, checkpoint: Path):
        from catalog.matching.laya import LayaEntityVerifier

        self.extractor = LayaEntityVerifier(checkpoint)
        self.cache: OrderedDict[tuple[str, str | None, str | None], dict] = OrderedDict()

    def build(self, rows: Sequence[tuple[ProductText, int]]) -> list[dict]:
        keys = [(product.title, product.brand, product.description) for product, _ in rows]
        features = {key: self.cache[key] for key in dict.fromkeys(keys) if key in self.cache}
        missing = {
            key: product
            for key, (product, _) in zip(keys, rows, strict=True)
            if key not in features
        }
        entries = list(missing.items())
        for offset in range(0, len(entries), 32):
            batch = entries[offset : offset + 32]
            entities = self.extractor.extract_many([product for _, product in batch])
            for (key, product), values in zip(batch, entities, strict=True):
                features[key] = _record(
                    product,
                    0,
                    normalize_text(values["brand"]),
                    values["model_number"],
                    values["capacity_gb"],
                    compact_model=True,
                )
        for key, record in features.items():
            self.cache[key] = record
            self.cache.move_to_end(key)
        while len(self.cache) > 4096:
            self.cache.popitem(last=False)
        return [
            dict(features[key], unique_id=record_id)
            for key, (_, record_id) in zip(keys, rows, strict=True)
        ]


def record_frame(records: list[dict]):
    import pandas as pd

    return pd.DataFrame.from_records(records).astype(
        {column: "string" for column in ("brand", "model_number", "residual_title", "capacity")}
    )


class SplinkScorer:
    def __init__(self, artifact: Path, *, laya_checkpoint: Path | None = None):
        import duckdb
        from splink import DuckDBAPI, Linker

        document = json.loads(artifact.read_text(encoding="utf-8"))
        expected_version = LAYA_FEATURE_VERSION if laya_checkpoint is not None else FEATURE_VERSION
        if document.get("feature_version") != expected_version:
            raise ValueError("Splink artifact uses a different catalog feature version")
        self.laya_records = None
        if laya_checkpoint is not None:
            if document.get("laya_sha256") != laya_feature_fingerprint(laya_checkpoint):
                raise ValueError("Laya extractor differs from the checkpoint used to fit Splink")
            self.laya_records = LayaRecords(laya_checkpoint)
        self.connection = duckdb.connect(":memory:", config={"threads": "2"})
        sample = record_frame([splink_record(ProductText(title="sample"), 0)])
        self.linker = Linker(
            sample,
            document["settings"],
            DuckDBAPI(connection=self.connection),
            set_up_basic_logging=False,
        )

    def prepare_offer(self, offer: ProductText) -> None:
        if self.laya_records is not None:
            self.laya_records.build([(offer, 0)])

    def score_pairs(
        self, offer: ProductText, candidates: Sequence[CatalogProduct]
    ) -> list[CandidateScore]:
        if not candidates:
            return []
        rows = [(offer, 0), *((candidate, candidate.id) for candidate in candidates)]
        records = (
            self.laya_records.build(rows)
            if self.laya_records is not None
            else [splink_record(product, record_id) for product, record_id in rows]
        )
        left = record_frame(records[:1])
        right = record_frame(records[1:])
        comparison = self.linker.inference.compare_two_records(left, right)
        try:
            return [
                CandidateScore(int(row["unique_id_r"]), float(row["match_probability"]))
                for row in comparison.as_record_dict()
            ]
        finally:
            comparison.drop_table_from_database_and_remove_from_cache()
