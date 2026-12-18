import hashlib
import json
from pathlib import Path
from random import Random

from catalog.matching.laya import (
    INSTRUCTIONS,
    QUESTION,
    LayaEntityVerifier,
    _proposals,
    _rank,
    _score,
    _select,
    _state,
    comparable,
)
from catalog.matching.normalization import normalize_text
from catalog.models import ProductText
from training.entities.baseline import deterministic_entities, extraction_metrics
from training.wdc import write_json


def load_labeled_splits(labels: Path, additional_labels: tuple[Path, ...] = ()) -> dict:
    splits: dict[str, list[dict]] = {name: [] for name in ("train", "validation", "test")}
    offer_ids, groups, titles = set(), set(), {}
    for path in (labels, *additional_labels):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            split = row["split"]
            if split not in splits:
                raise ValueError(f"Unknown entity split: {split}")
            offer_id, group = row["offer_id"], row["product_group"]
            if offer_id in offer_ids or group in groups:
                raise ValueError(f"Duplicate offer or product group: {offer_id}, {group}")
            title = normalize_text(row["input"]["title"])
            if titles.setdefault(title, split) != split:
                raise ValueError(
                    f"Listing title appears in multiple splits: {row['input']['title']}"
                )
            offer_ids.add(offer_id)
            groups.add(group)
            splits[split].append(row)
    if not all(splits.values()):
        raise ValueError("Expected nonempty train, validation, and test splits")
    return splits


def _write_samples(path: Path, rows: list[dict], brands: list[str]) -> None:
    random = Random(17)
    samples = []
    for row in rows:
        product = ProductText(**row["input"])
        for field, options in _proposals(product, brands).items():
            expected = comparable(field, row["labels"][field])
            positives = [pair for pair in options if comparable(field, pair[0]) == expected]
            negatives = [pair for pair in options if comparable(field, pair[0]) != expected]
            selected = negatives[:1] + random.sample(negatives[1:], min(1, len(negatives[1:])))
            for value, prior in positives + selected:
                samples.append(
                    {
                        "state": _state(product, field, value, prior),
                        "questions": QUESTION,
                        "expected": {"correct": comparable(field, value) == expected},
                    }
                )
    random.shuffle(samples)
    with path.open("x", encoding="utf-8") as stream:
        for sample in samples:
            print(json.dumps(sample, ensure_ascii=False), file=stream)


def _choose_policy(
    rows: list[dict], scores: list[dict], *, weights: tuple[float, ...] = (0, 0.25, 0.5, 0.75, 1)
) -> dict:
    policy = {}
    for field in INSTRUCTIONS:
        annotated = [
            (gold_values(field, row["labels"][field]), score[field])
            for row, score in zip(rows, scores, strict=True)
            if field in row["labels"]
        ]
        labeled = sum(bool(values) for values, _ in annotated)
        best = (-1.0, -1.0, 0.0, 0.0)
        for weight in weights:
            ranked = [_rank(options, weight) for _, options in annotated]
            for cutoff in {score for score, value in ranked if value is not None} | {1.01}:
                guesses = [
                    comparable(field, value) if score >= cutoff else None for score, value in ranked
                ]
                correct = sum(
                    guess in values for (values, _), guess in zip(annotated, guesses, strict=True)
                )
                predicted = sum(value is not None for value in guesses)
                f1 = 2 * correct / (predicted + labeled) if predicted + labeled else 0.0
                precision = correct / predicted if predicted else 0.0
                best = max(best, (f1, precision, weight, cutoff))
        _, _, weight, cutoff = best
        policy[field] = {"laya_weight": weight, "cutoff": cutoff}
    return policy


def gold_values(field: str, label) -> set:
    """Normalize the accepted values for a field annotated as present or absent."""
    values = label if isinstance(label, (list, tuple)) else (label,)
    return {comparable(field, value) for value in values if value is not None}


def compare_checkpoint(rows: list[dict], extractor: LayaEntityVerifier) -> dict:
    products = [ProductText(**row["input"]) for row in rows]
    scored = _score(extractor.agent, products, extractor.settings["brands"])
    return _compare(rows, products, scored, extractor.settings["policy"])


def _compare(
    rows: list[dict],
    products: list[ProductText],
    scores: list[dict],
    policy: dict,
    *,
    include_deterministic: bool = True,
) -> dict:
    predictions = [_select(item, policy) for item in scores]
    tuned = extraction_metrics(rows, predictions)
    coverage = {}
    for field, counts in tuned.items():
        available = 0
        for row, item in zip(rows, scores, strict=True):
            expected = comparable(field, row["labels"][field])
            available += expected is not None and any(
                comparable(field, value) == expected for value, _, _ in item[field]
            )
        coverage[field] = {"available": available, "labeled": counts["labeled"]}
    result = {
        "laya": tuned,
        "candidate_coverage": coverage,
        "predictions": {
            str(row["offer_id"]): value for row, value in zip(rows, predictions, strict=True)
        },
    }
    if include_deterministic:
        rules = [
            deterministic_entities(product, row["offer_id"])
            for row, product in zip(rows, products, strict=True)
        ]
        result["deterministic"] = extraction_metrics(rows, rules)
    return result


def evaluate_verifier(
    rows: list[dict],
    agent,
    brands: list[str],
    *,
    include_deterministic: bool = True,
    fixed_policy: dict | None = None,
) -> dict:
    splits = {
        split: [row for row in rows if row["split"] == split] for split in ("validation", "test")
    }
    products = {
        split: [ProductText(**row["input"]) for row in group] for split, group in splits.items()
    }
    scored = {split: _score(agent, group, brands) for split, group in products.items()}
    # Keep the operating point tied to real listings even when stress cases are available.
    calibration = [
        (row, score)
        for row, score in zip(splits["validation"], scored["validation"], strict=True)
        if row.get("cohort") != "synthetic"
    ]
    if not calibration:
        raise ValueError("Entity policy calibration requires real validation offers")
    validation_rows, validation_scores = map(list, zip(*calibration, strict=True))
    policy = _choose_policy(validation_rows, validation_scores)
    controls = {
        "prior_only": _choose_policy(validation_rows, validation_scores, weights=(0.0,)),
        "laya_only": _choose_policy(validation_rows, validation_scores, weights=(1.0,)),
    }
    report = {"policy": policy, "control_policies": controls}
    for split, group in splits.items():
        report[split] = _compare(
            group,
            products[split],
            scored[split],
            policy,
            include_deterministic=include_deterministic,
        )
        for name, preset in controls.items():
            report[split][name] = extraction_metrics(
                group, [_select(item, preset) for item in scored[split]]
            )
        if fixed_policy is not None:
            report[split]["fixed_policy_predictions"] = {
                str(row["offer_id"]): _select(item, fixed_policy)
                for row, item in zip(group, scored[split], strict=True)
            }
    return report


def train_verifier(
    labels: Path, base: Path, output: Path, *, epochs: int = 5, freeze_encoder: bool = True
) -> dict:
    import laya
    from laya.train import TrainConfig, finetune

    splits = load_labeled_splits(labels)
    rows = [row for group in splits.values() for row in group]
    brands = sorted({row["labels"]["brand"] for row in splits["train"] if row["labels"]["brand"]})
    output.mkdir(parents=True)
    train_path, validation_path = output / "train.jsonl", output / "validation.jsonl"
    _write_samples(train_path, splits["train"], brands)
    _write_samples(validation_path, splits["validation"], brands)
    checkpoint = output / "checkpoint"
    config = TrainConfig(
        epochs=epochs,
        freeze_encoder=freeze_encoder,
        loss="soft-ce",
        seed=17,
        calib_seed=17,
        head_lr=2e-4,
        micro_batch=8,
        grad_accum=2,
        max_len=320,
        head_max_len=112,
        eval_data=str(validation_path),
        log_every=25,
    )
    fit = finetune(str(train_path), str(base), str(checkpoint), config, device="cpu")
    agent = laya.load(str(checkpoint.resolve()), device="cpu", compile=False)
    evaluation = evaluate_verifier(rows, agent, brands)
    fingerprint = hashlib.sha256(labels.read_bytes()).hexdigest()
    write_json(
        checkpoint / "entity-verifier.json",
        {
            "brands": brands,
            "policy": evaluation["policy"],
            "labels_sha256": fingerprint,
        },
    )
    report = {
        "labels_sha256": fingerprint,
        "epochs": epochs,
        "freeze_encoder": freeze_encoder,
        "train_questions": fit["train_items"],
        "epoch_loss": fit["epoch_loss"],
        **evaluation,
    }
    write_json(output / "comparison.json", report)
    return report
