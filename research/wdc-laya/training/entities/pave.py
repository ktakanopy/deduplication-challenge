import hashlib
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from random import Random

from catalog.matching.laya import (
    INSTRUCTIONS,
    QUESTION,
    LayaEntityVerifier,
    _prior,
    _proposals,
    _score,
    _select,
    _state,
    comparable,
)
from catalog.matching.normalization import normalize_text
from catalog.models import ProductText
from training.entities.baseline import deterministic_entities
from training.entities.epochs import _cross_fitted_accuracy
from training.entities.verifier import _choose_policy, gold_values, load_labeled_splits
from training.wdc import development_splits, test_split, write_json

REVISION = "66a4cfd75087353d05471ae452a1a4a1fc9075af"
_CAPACITY = re.compile(r"(\d+(?:[.,]\d+)?)\s*-?\s*(tb|gb|mb)", re.I)
_STORAGE = re.compile(
    r"\b(?:hard[ -]drives?|hdd|ssd|solid[ -]state|flash[ -]card|secure[ -]digital|sdhc|sdxc)\b",
    re.I,
)
_OTHER_CAPACITY = re.compile(r"\b(?:memory|controller|ups|power supply|processor)\b", re.I)
_ATTRIBUTES = {
    "brand": ("Brand", "Manufacturer"),
    "model_number": ("Part Number", "Model Number", "Manufacturer Stock Number"),
}
_DISTRACTORS = {
    "brand": ("Product Type", "Color(s)", "Color", "Material", "Metal Type"),
    "model_number": ("Clock Speed", "Rotational Speed", "Cache", "Weight", "Voltage", "Capacity"),
    "capacity_gb": ("Cache", "Bus Speed", "Interface"),
}


def _labels(source: dict) -> dict:
    scores = source["target_scores"]
    labels = {}
    for field, keys in _ATTRIBUTES.items():
        if any(key in scores for key in keys):
            labels[field] = sorted(
                {value for key in keys for value in scores.get(key, {}) if value != "n/a"}
            )
    types = " ".join(value for value in scores.get("Product Type", {}) if value != "n/a")
    if source["category"] == "Computers And Accessories" and "Capacity" in scores:
        if _STORAGE.search(types):
            values = set()
            for value in scores["Capacity"]:
                if match := _CAPACITY.fullmatch(value):
                    amount, unit = match.groups()
                    multiplier = {"tb": 1000, "gb": 1, "mb": Decimal("0.001")}[unit.casefold()]
                    values.add(
                        format((Decimal(amount.replace(",", ".")) * multiplier).normalize(), "f")
                    )
            if values or set(scores["Capacity"]) == {"n/a"}:
                labels["capacity_gb"] = sorted(values)
        elif _OTHER_CAPACITY.search(types):
            labels["capacity_gb"] = []
    return labels


def _read(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        source = json.loads(line)
        product = ProductText(title=source["input_title"], description=source["input_description"])
        if labels := _labels(source):
            rows.append(
                {
                    "id": int(source["id"]),
                    "group": int(source["cluster_id"]),
                    "product": product,
                    "category": source["category"],
                    "labels": labels,
                    "attributes": source["target_scores"],
                }
            )
    return rows


def _model_keys(row: dict) -> set[str]:
    return {
        value
        for value in gold_values("model_number", row["labels"].get("model_number"))
        if len(value) >= 5 and any(c.isdigit() for c in value)
    }


def _split(
    train: list[dict], test: list[dict], legacy: dict, raw: Path
) -> tuple[list[dict], list[dict], int]:
    held_out = legacy["validation"] + legacy["test"]
    ids = {row["offer_id"] for row in held_out} | {row["id"] for row in test}
    groups = {row["product_group"] for row in held_out} | {row["group"] for row in test}
    titles = {normalize_text(row["input"]["title"]) for row in held_out}
    titles.update(normalize_text(row["product"].title) for row in test)
    keys = set().union(*(_model_keys(row) for row in held_out + test))
    for split in (development_splits(raw, "small")[1], test_split(raw, 100)):
        ids.update(split.records)
        groups.update(split.cluster_ids)
        titles.update(normalize_text(o.product.title) for o in split.records.values())
    eligible = [
        row
        for row in train
        if row["id"] not in ids
        and row["group"] not in groups
        and normalize_text(row["product"].title) not in titles
        and not (_model_keys(row) & keys)
    ]
    by_category = defaultdict(list)
    for row in eligible:
        by_category[row["category"]].append(row)
    random = Random(17)
    validation = []
    for group in by_category.values():
        validation.extend(random.sample(group, round(len(group) * 0.2)))
    ids = {row["id"] for row in validation}
    groups = {row["group"] for row in validation}
    titles = {normalize_text(row["product"].title) for row in validation}
    keys = set().union(*(_model_keys(row) for row in validation))
    training = [
        row
        for row in eligible
        if row["id"] not in ids
        and row["group"] not in groups
        and normalize_text(row["product"].title) not in titles
        and not (_model_keys(row) & keys)
    ]
    return training, validation, len(train) - len(training) - len(validation)


def _questions(rows: list[dict], brands: list[str], path: Path) -> dict:
    random = Random(17)
    counts: Counter = Counter()
    pool = defaultdict(set)
    for row in rows:
        for field, values in row["labels"].items():
            pool[row["category"], field].update(values)
    pools = {key: sorted(values) for key, values in pool.items()}
    known = {comparable("brand", value) for value in brands}
    offers = rows[:]
    random.shuffle(offers)
    used = 0
    questions = []
    for row in offers:
        product = row["product"]
        visible_product = product.model_copy(
            update={"description": (product.description or "")[:560]}
        )
        visible = f"{product.title}\n{visible_product.description}"
        proposals = _proposals(visible_product, brands)
        choices = {}
        for field, values in row["labels"].items():
            keys = gold_values(field, values)
            positive = [value for value, _ in proposals[field] if comparable(field, value) in keys]
            if field != "capacity_gb":
                positive += [v for v in values if re.search(re.escape(v), visible, re.I)]
            if values and not positive:
                continue
            distractors = set()
            for tag in _DISTRACTORS[field]:
                for value in row["attributes"].get(tag, {}):
                    if value != "n/a":
                        if field == "capacity_gb":
                            if match := _CAPACITY.fullmatch(value):
                                amount, unit = match.groups()
                                # Cache is commonly labeled in MB, while bus speed is commonly Gb.
                                if unit.casefold() in ("mb", "gb"):
                                    amount = Decimal(amount.replace(",", "."))
                                    distractors.add(
                                        amount / 1000 if unit.casefold() == "mb" else amount
                                    )
                        else:
                            distractors.add(comparable(field, value))
            negative = [
                value
                for value, _ in proposals[field]
                if comparable(field, value) not in keys
                and (not values or comparable(field, value) in distractors)
            ]
            if not negative and positive:
                # Use a verified value from another offer that is absent from this input.
                for value in random.sample(
                    pools[row["category"], field], len(pools[row["category"], field])
                ):
                    if comparable(field, value) not in keys and not re.search(
                        rf"(?<!\w){re.escape(value)}(?!\w)", visible, re.I
                    ):
                        negative = [value]
                        break
            if positive or negative:
                choices[field] = (positive, negative)
        if not choices:
            continue
        field = min(choices, key=lambda f: (counts[f, True] + counts[f, False], f))
        positive, negative = choices[field]
        for values, expected in ((positive, True), (negative, False)):
            if values:
                value = values[0]
                prior = _prior(product, field, value, known)
                questions.append(
                    {
                        "state": _state(product, field, value, prior),
                        "questions": QUESTION,
                        "expected": {"correct": expected},
                    }
                )
                counts[field, expected] += 1
        used += 1
    random.shuffle(questions)
    with path.open("x", encoding="utf-8") as stream:
        for row in questions:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    return {
        "offers": used,
        "questions": len(questions),
        "fields": {
            field: {"positive": counts[field, True], "negative": counts[field, False]}
            for field in INSTRUCTIONS
        },
    }


def _measure(
    rows: list[dict], predictions: list[dict], *, proposals: list[dict] | None = None
) -> dict:
    counts = {field: Counter() for field in INSTRUCTIONS}
    exact = 0
    blocked = 0
    for index, (row, prediction) in enumerate(zip(rows, predictions, strict=True)):
        success = True
        missing = False
        for field, value in row["labels"].items():
            gold = gold_values(field, value)
            guess = comparable(field, prediction[field])
            correct = guess in gold if gold else guess is None
            counts[field].update(
                {
                    "total": 1,
                    "exact": correct,
                    "labeled": bool(gold),
                    "predicted": guess is not None,
                    "true_positive": guess in gold,
                }
            )
            if proposals is not None:
                covered = any(comparable(field, v) in gold for v, _, _ in proposals[index][field])
                counts[field]["covered"] += covered
                missing |= bool(gold) and not covered
            success &= correct
        exact += success
        blocked += missing
    report = {
        "all_fields": {"correct": exact, "total": len(rows)},
        "fields": {f: dict(values) for f, values in counts.items()},
    }
    if proposals is not None:
        report["offers_missing_gold_candidate"] = blocked
    return report


def _measure_scored(rows: list[dict], scores: list[dict], policy: dict) -> dict:
    return _measure(rows, [_select(options, policy) for options in scores], proposals=scores)


def _rule_metrics(rows: list[dict]) -> dict:
    return _measure(rows, [deterministic_entities(row["product"], row["id"]) for row in rows])


def _training_accuracy(agent, path: Path) -> dict:
    samples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    answers = agent.predict_batch(
        [row["state"] for row in samples], QUESTION, batch_size=16, sort_by_length=True
    )
    correct = sum(
        (answer["answers"]["correct"]["noul"] >= 0.5) == sample["expected"]["correct"]
        for answer, sample in zip(answers, samples, strict=True)
    )
    return {"correct": correct, "total": len(samples)}


def fit_pave(
    train_source: Path,
    test_source: Path,
    labels: Path,
    additional_labels: tuple[Path, ...],
    raw: Path,
    base: Path,
    baseline: Path,
    output: Path,
) -> dict:
    """Fine-tune the full extractor using explicitly annotated PAVE fields."""
    from laya.train import TrainConfig, finetune

    legacy = load_labeled_splits(labels, additional_labels)
    test = _read(test_source)
    training, validation, excluded = _split(_read(train_source), test, legacy, raw)
    brands = sorted({brand for row in training for brand in row["labels"].get("brand", [])})
    output.mkdir(parents=True)
    train = output / "train.jsonl"
    sizes = _questions(training, brands, train)
    sizes.update(validation=len(validation), test=len(test), excluded_training_candidates=excluded)
    print("PAVE data:", sizes, flush=True)
    checkpoint = output / "checkpoint"
    config = TrainConfig(
        epochs=1,
        freeze_encoder=False,
        loss="soft-ce",
        seed=17,
        calib_frac=0,
        encoder_lr=2.5e-5,
        head_lr=1e-4,
        micro_batch=8,
        grad_accum=4,
        max_len=256,
        head_max_len=112,
        log_every=20,
    )
    fit = finetune(str(train), str(base), str(checkpoint), config, device="cpu")
    evaluation = {"validation": validation, "pave_test": test, "wdc_test": [], "synthetic_test": []}
    for row in legacy["test"]:
        split = "synthetic_test" if row.get("cohort") == "synthetic" else "wdc_test"
        evaluation[split].append(
            {**row, "id": row["offer_id"], "product": ProductText(**row["input"])}
        )
    report = {
        "source_revision": REVISION,
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (train_source, test_source)
        },
        "sizes": sizes,
        "train_items": fit["train_items"],
        "train_questions_sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
        "training": fit["train_report"]["training"],
        "epoch_loss": fit["epoch_loss"],
        "baseline": str(baseline),
        "base": str(base),
        "checkpoint": str(checkpoint),
        "models": {"rules": {split: _rule_metrics(rows) for split, rows in evaluation.items()}},
        "policies": {},
    }
    for name, path in (("pave", checkpoint), ("previous", baseline)):
        if name == "pave":
            import laya

            agent = laya.load(str(path.resolve()), device="cpu", compile=False)
            vocabulary = brands
        else:
            extractor = LayaEntityVerifier(path)
            agent, vocabulary = extractor.agent, extractor.settings["brands"]
        scored = {
            split: _score(agent, [row["product"] for row in rows], vocabulary)
            for split, rows in evaluation.items()
        }
        policy = _choose_policy(validation, scored["validation"])
        report["policies"][name] = policy
        if name == "pave":
            write_json(checkpoint / "entity-verifier.json", {"brands": brands, "policy": policy})
            prior = _choose_policy(validation, scored["validation"], weights=(0.0,))
            report["policies"]["prior_only"] = prior
            report["models"]["prior_only"] = {
                split: _measure_scored(rows, scored[split], prior)
                for split, rows in evaluation.items()
            }
            wdc_validation = [
                row for row in legacy["validation"] if row.get("cohort") != "synthetic"
            ]
            wdc_scores = _score(
                agent, [ProductText(**row["input"]) for row in wdc_validation], vocabulary
            )
            wdc_policy = _choose_policy(wdc_validation, wdc_scores)
            report["wdc_recalibration"] = {
                "policy": wdc_policy,
                "validation_cross_fitted": _cross_fitted_accuracy(wdc_validation, wdc_scores),
                "pave_policy_validation": _measure_scored(wdc_validation, wdc_scores, policy),
                "scores": {
                    "wdc_validation": _measure_scored(wdc_validation, wdc_scores, wdc_policy),
                    **{
                        split: _measure_scored(evaluation[split], scored[split], wdc_policy)
                        for split in ("wdc_test", "synthetic_test")
                    },
                },
            }
            report["training_accuracy"] = _training_accuracy(agent, train)
        report["models"][name] = {
            split: _measure_scored(rows, scored[split], policy)
            for split, rows in evaluation.items()
        }
        print(
            name,
            {split: item["all_fields"] for split, item in report["models"][name].items()},
            flush=True,
        )
    write_json(output / "comparison.json", report)
    return report
