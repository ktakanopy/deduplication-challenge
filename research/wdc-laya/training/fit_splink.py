from collections import Counter
from importlib.metadata import version
from math import comb
from pathlib import Path

from catalog.matching.splink import (
    FEATURE_VERSION,
    LAYA_FEATURE_VERSION,
    LayaRecords,
    laya_feature_fingerprint,
    record_frame,
    splink_record,
)
from training.wdc import development_splits, sample_pairs, write_json


def _smooth_probabilities(settings: dict) -> None:
    for comparison in settings["comparisons"]:
        levels = [
            level for level in comparison["comparison_levels"] if not level.get("is_null_level")
        ]
        for parameter in ("m_probability", "u_probability"):
            values = []
            for level in levels:
                estimate = level.get(parameter)
                values.append(
                    max(float(estimate), 0.0001) if isinstance(estimate, (int, float)) else 0.0001
                )
            total = sum(values)
            for level, value in zip(levels, values, strict=True):
                level[parameter] = value / total


def train_splink(
    data: Path,
    size: str,
    output: Path,
    *,
    seed: int = 17,
    limit: int | None = None,
    laya_checkpoint: Path | None = None,
) -> dict:
    import duckdb
    import pandas as pd
    import splink.comparison_library as comparisons
    from splink import DuckDBAPI, Linker, SettingsCreator

    train, _validation = development_splits(data, size)
    pairs = sample_pairs(train, limit, seed)
    records = {offer.id: offer for pair in pairs for offer in (pair.left, pair.right)}
    clusters = Counter(offer.cluster_id for offer in records.values())
    prior = (sum(comb(count, 2) for count in clusters.values()) + 0.5) / (comb(len(records), 2) + 1)
    settings = SettingsCreator(
        link_type="dedupe_only",
        comparisons=[
            comparisons.ExactMatch("brand"),
            comparisons.ExactMatch("model_number"),
            comparisons.JaroWinklerAtThresholds("residual_title", [0.94, 0.86, 0.7]),
            comparisons.ExactMatch("capacity"),
        ],
        probability_two_random_records_match=prior,
    )
    rows = [(offer.product, offer.id) for offer in records.values()]
    if laya_checkpoint is None:
        features = record_frame([splink_record(product, record_id) for product, record_id in rows])
        feature_version = FEATURE_VERSION
    else:
        features = record_frame(LayaRecords(laya_checkpoint).build(rows))
        feature_version = LAYA_FEATURE_VERSION
    labeled_matches = sorted({pair.key for pair in pairs if pair.label == 1})
    labels = pd.DataFrame(labeled_matches, columns=["unique_id_l", "unique_id_r"])
    with duckdb.connect(":memory:", config={"threads": "2"}) as connection:
        linker = Linker(
            features, settings, DuckDBAPI(connection=connection), set_up_basic_logging=False
        )
        linker.training.estimate_u_using_random_sampling(
            max_pairs=min(100_000, comb(len(records), 2)), seed=seed
        )
        labels_table = linker.table_management.register_labels_table(labels, overwrite=True)
        linker.training.estimate_m_from_pairwise_labels(labels_table)
        fitted = linker.misc.save_model_to_json()

    _smooth_probabilities(fitted)
    document = {
        "feature_version": feature_version,
        "splink_version": version("splink"),
        "settings": fitted,
        "train": train.manifest(),
        "seed": seed,
        "sampled_pairs": len(pairs),
        "training_records": len(records),
        "m_labeled_matches": len(labeled_matches),
        "u_random_pair_cap": min(100_000, comb(len(records), 2)),
        "minimum_level_weight": 0.0001,
    }
    if laya_checkpoint is not None:
        document["laya_sha256"] = laya_feature_fingerprint(laya_checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, document)
    return {"artifact": str(output), "sampled_pairs": len(pairs)}
