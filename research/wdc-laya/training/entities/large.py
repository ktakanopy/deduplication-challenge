import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from catalog.matching.laya import (
    INSTRUCTIONS,
    QUESTION,
    LayaEntityVerifier,
    _proposals,
    _select,
    _state,
    comparable,
)
from catalog.matching.normalization import normalize_text
from catalog.models import ProductText
from training.entities.baseline import deterministic_entities
from training.entities.verifier import _write_samples, evaluate_verifier, load_labeled_splits
from training.wdc import development_splits, write_json

_SYSTEM_MEMORY = re.compile(
    r"\b(?:ddr[2-5]l?|[sru]?dimm|so[ -]?dimm|dram|ram(?:kit)?|valueram|pc[2345]-?\d{4,5})\b",
    re.I,
)
_MEMORY_KIT = re.compile(r"\(\s*\d+\s*[x×]\s*\d+\s*gb\s*\)", re.I)
_MEMORY_TIMING = re.compile(r"\bcl\d+\b", re.I)
_STORAGE_OR_GRAPHICS = re.compile(
    r"\b(?:ssd|hdd|nvme|emmc|solid.state|hard.drive|flash.drive|memory.card|sdhc|sdxc|"
    r"graphics.card|gddr[3-7]|internal.storage)\b",
    re.I,
)
_NON_MODEL_SPEC = re.compile(r"(?:\d+(?:[.,]\d+)?\s*ml|\d+-in-\d+|\d+-string)\Z", re.I)


def _is_invalid_weak_positive(product: ProductText, field: str, value: str) -> bool:
    """Reject weak positives with clear evidence that the value has a different role."""
    title = product.title
    listing = f"{title}\n{product.description or ''}"
    if field == "capacity_gb":
        memory = _SYSTEM_MEMORY.search(listing) or (
            _MEMORY_KIT.search(title) and _MEMORY_TIMING.search(title)
        )
        return bool(memory and not _STORAGE_OR_GRAPHICS.search(listing))
    if field == "model_number":
        return bool(
            _NON_MODEL_SPEC.fullmatch(value)
            or re.search(rf"(?<!\w){re.escape(value)}\.\d", title, re.I)
            or (value.casefold() == "coq10" and "ubiquinol" in listing.casefold())
        )
    return False


def weak_samples(
    data: Path, rows: list[dict], brands: list[str], *, limit: int | None = None
) -> tuple[list[dict], dict]:
    train, development = development_splits(data, "large")
    held_out = {row["product_group"] for row in rows if row["split"] != "train"}
    held_out_titles = {
        normalize_text(row["input"]["title"]) for row in rows if row["split"] != "train"
    }
    manual = {row["offer_id"] for row in rows if row["split"] == "train"}
    manual_labels = {row["product_group"]: row["labels"] for row in rows if row["split"] == "train"}
    offers = [
        offer
        for offer in (*train.records.values(), *development.records.values())
        if offer.cluster_id not in held_out
        and normalize_text(offer.product.title) not in held_out_titles
    ]
    votes = defaultdict(Counter)
    seen_votes = set()
    candidates = {}
    for offer in offers:
        options = _proposals(offer.product, brands)
        candidates[offer.id] = options
        for field, value in deterministic_entities(offer.product, offer.id).items():
            if value is None or (field == "capacity_gb" and comparable(field, value) < 1):
                continue
            key = comparable(field, value)
            vote = offer.cluster_id, field, normalize_text(offer.product.title), key
            if vote not in seen_votes and any(
                comparable(field, proposal) == key for proposal, _ in options[field]
            ):
                votes[offer.cluster_id, field][key] += 1
                seen_votes.add(vote)

    targets = {
        key: next(iter(counts))
        for key, counts in votes.items()
        if len(counts) == 1 and counts.total() >= 2
    }
    for group, labels in manual_labels.items():
        for field, label in labels.items():
            targets[group, field] = comparable(field, label)

    random = Random(17)
    random.shuffle(offers)
    samples = []
    fields: Counter = Counter()
    positives: Counter = Counter()
    corrected: Counter = Counter()
    group_counts: Counter = Counter()
    sampled_titles = set()
    for offer in offers:
        if limit is not None and len(samples) >= limit:
            break
        title = normalize_text(offer.product.title)
        if offer.id in manual or group_counts[offer.cluster_id] >= 2 or title in sampled_titles:
            continue
        choices = {}
        for field, options in candidates[offer.id].items():
            target = targets.get((offer.cluster_id, field))
            if target is None:
                continue
            correct = next((pair for pair in options if comparable(field, pair[0]) == target), None)
            if correct is not None:
                choices[field] = (
                    correct,
                    next((pair for pair in options if pair != correct), None),
                )
        if not choices:
            continue
        field = min(choices, key=fields.__getitem__)
        correct, incorrect = choices[field]
        answer = incorrect is None or 2 * positives[field] <= fields[field]
        value, prior = correct if answer else incorrect
        fields[field] += 1
        # Keep candidate sampling balanced by the original votes and correct the labels afterward.
        positives[field] += answer
        if answer and _is_invalid_weak_positive(offer.product, field, value):
            answer = False
            corrected[field] += 1
        group_counts[offer.cluster_id] += 1
        sampled_titles.add(title)
        samples.append(
            {
                "state": _state(offer.product, field, value, prior),
                "questions": QUESTION,
                "expected": {"correct": answer},
            }
        )
    return samples, {
        "wdc_offers": len(train.records) + len(development.records),
        "eligible_wdc_offers": len(offers),
        "weak_offers": len(samples),
        "weak_fields": dict(fields),
        "weak_positive": dict(positives - corrected),
        "corrected_weak_positives": dict(corrected),
        "weak_groups": len(group_counts),
    }


def exact_accuracy(rows: list[dict], predictions: list[dict]) -> dict:
    hits = Counter()
    for row, prediction in zip(rows, predictions, strict=True):
        correct = {
            field: comparable(field, row["labels"][field]) == comparable(field, prediction[field])
            for field in INSTRUCTIONS
        }
        hits.update({field: value for field, value in correct.items()})
        hits["all_fields"] += all(correct.values())
    return {
        field: {"correct": hits[field], "total": len(rows)}
        for field in (*INSTRUCTIONS, "all_fields")
    }


def _cohort_indices(rows: list[dict]) -> dict:
    cohorts = defaultdict(list)
    for index, row in enumerate(rows):
        cohort = row.get("cohort", "wdc_original")
        cohorts[cohort].append(index)
        if cohort == "synthetic":
            cohorts[f"synthetic/{row['category']}"].append(index)
    return cohorts


def _accuracy_for_indices(rows: list[dict], predictions: list[dict], indices: list[int]) -> dict:
    return exact_accuracy([rows[i] for i in indices], [predictions[i] for i in indices])


def benchmark_checkpoints(
    labels: Path,
    additional_labels: tuple[Path, ...],
    baseline: Path,
    checkpoints: dict[str, Path],
) -> dict:
    """Compare saved extractors with a shared real validation and held-out test split."""
    splits = load_labeled_splits(labels, additional_labels)
    rows = splits["validation"] + splits["test"]
    report = {
        "labels_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (labels, *additional_labels)
        },
        "models": {},
    }
    for name, checkpoint in {"recalibrated": baseline, **checkpoints}.items():
        extractor = LayaEntityVerifier(checkpoint)
        settings = extractor.settings
        evaluation = evaluate_verifier(
            rows,
            extractor.agent,
            settings["brands"],
            include_deterministic=False,
            fixed_policy=settings["policy"] if name == "recalibrated" else None,
        )
        del extractor
        models = {name: (evaluation["policy"], "predictions")}
        if name == "recalibrated":
            models["deployed"] = (settings["policy"], "fixed_policy_predictions")
        for model, (policy, prediction_key) in models.items():
            result = {"checkpoint": str(checkpoint), "policy": policy}
            for split in ("validation", "test"):
                group = splits[split]
                predictions = [evaluation[split][prediction_key][str(r["offer_id"])] for r in group]
                cohorts = _cohort_indices(group)
                cohorts["wdc_all"] = [
                    i for i, row in enumerate(group) if row.get("cohort") != "synthetic"
                ]
                result[split] = {
                    "all": exact_accuracy(group, predictions),
                    **{
                        cohort: _accuracy_for_indices(group, predictions, indices)
                        for cohort, indices in cohorts.items()
                    },
                    "candidate_coverage": evaluation[split]["candidate_coverage"],
                }
            report["models"][model] = result
    return report


def _training_brands(rows: list[dict]) -> list[str]:
    return sorted(
        {
            row["labels"]["brand"]
            for row in rows
            if row["labels"]["brand"] and row.get("cohort") != "synthetic"
        }
    )


def _write_training_questions(
    data: Path,
    splits: dict,
    brands: list[str],
    output: Path,
    weak_limit: int,
) -> tuple[Path, dict]:
    manual, train = output / "manual.jsonl", output / "train.jsonl"
    _write_samples(manual, splits["train"], brands)
    rows = [row for group in splits.values() for row in group]
    samples, size = weak_samples(data, rows, brands, limit=weak_limit)
    manual_samples = manual.read_text(encoding="utf-8").splitlines()
    lines = [json.dumps(row, ensure_ascii=False) for row in samples] + manual_samples
    Random(17).shuffle(lines)
    with train.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    size.update(
        manual_train=len(splits["train"]),
        synthetic_train=sum(row.get("cohort") == "synthetic" for row in splits["train"]),
        manual_questions=len(manual_samples),
        validation=len(splits["validation"]),
        test=len(splits["test"]),
        questions=len(lines),
    )
    return train, size


def train_large(
    labels: Path,
    data: Path,
    base: Path,
    output: Path,
    *,
    additional_labels: tuple[Path, ...] = (),
    weak_limit: int = 240,
    device: str = "cpu",
) -> dict:
    import laya
    from laya.train import TrainConfig, finetune

    if weak_limit < 0:
        raise ValueError("Weak training limit must be nonnegative")
    splits = load_labeled_splits(labels, additional_labels)
    rows = [row for group in splits.values() for row in group]
    brands = _training_brands(splits["train"])
    output.mkdir(parents=True)
    train, size = _write_training_questions(data, splits, brands, output, weak_limit)
    validation = output / "validation.jsonl"
    _write_samples(validation, splits["validation"], brands)
    print(
        f"Treino: {size['weak_offers']} anúncios WDC com rótulo automático + "
        f"{size['manual_train']} manuais ({size['questions']} perguntas).",
        flush=True,
    )
    config = TrainConfig(
        epochs=1,
        freeze_encoder=True,
        loss="soft-ce",
        seed=17,
        calib_seed=17,
        # Fit the offer-level selection policy on real validation offers below.
        # Laya's question-level random calibration could reuse the same listing.
        calib_frac=0,
        head_lr=5e-5,
        micro_batch=16,
        grad_accum=2,
        max_len=224,
        head_max_len=112,
        eval_data=str(validation),
        log_every=20,
    )
    checkpoint = output / "checkpoint"
    fit = finetune(str(train), str(base), str(checkpoint), config, device=device)
    agent = laya.load(str(checkpoint.resolve()), device=device, compile=False)
    evaluation = evaluate_verifier(rows, agent, brands, include_deterministic=False)
    del agent
    fingerprint = hashlib.sha256(labels.read_bytes()).hexdigest()
    supplemental_fingerprints = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in additional_labels
    }
    write_json(
        checkpoint / "entity-verifier.json",
        {
            "brands": brands,
            "policy": evaluation["policy"],
            "labels_sha256": fingerprint,
            "additional_labels_sha256": supplemental_fingerprints,
        },
    )
    warm = LayaEntityVerifier(base)
    warm_evaluation = evaluate_verifier(
        rows,
        warm.agent,
        warm.settings["brands"],
        include_deterministic=False,
        fixed_policy=warm.settings["policy"],
    )
    for split in ("validation", "test"):
        group = splits[split]
        products = [ProductText(**row["input"]) for row in group]
        before = warm_evaluation[split]
        after = evaluation[split]
        tuned_predictions = [after["predictions"][str(row["offer_id"])] for row in group]
        prior = [
            _select(
                {
                    field: [(value, 0.0, rank) for value, rank in options]
                    for field, options in _proposals(product, brands).items()
                },
                evaluation["control_policies"]["prior_only"],
            )
            for product in products
        ]
        warm_predictions = [before["predictions"][str(row["offer_id"])] for row in group]
        methods = {
            "candidate_rules": prior,
            "deployed": [before["fixed_policy_predictions"][str(row["offer_id"])] for row in group],
            "before": warm_predictions,
            "after": tuned_predictions,
        }
        evaluation[split]["accuracy"] = {
            method: exact_accuracy(group, predictions) for method, predictions in methods.items()
        }
        evaluation[split]["cohort_accuracy"] = {
            cohort: {
                method: _accuracy_for_indices(group, predictions, indices)
                for method, predictions in methods.items()
            }
            for cohort, indices in _cohort_indices(group).items()
        }
        evaluation[split]["baseline_predictions"] = {
            method: {
                str(row["offer_id"]): prediction
                for row, prediction in zip(group, predictions, strict=True)
            }
            for method, predictions in methods.items()
            if method != "after"
        }
    report = {
        "labels_sha256": fingerprint,
        "additional_labels_sha256": supplemental_fingerprints,
        "sizes": size,
        "device": device,
        "epochs": config.epochs,
        "warm_start": str(base),
        "warm_policy": warm_evaluation["policy"],
        "train_questions": fit["train_items"],
        "calibration_questions": fit["calibration_items"],
        "validation_questions": fit["eval_items"],
        "epoch_loss": fit["epoch_loss"],
        **evaluation,
    }
    write_json(output / "comparison.json", report)
    return report
