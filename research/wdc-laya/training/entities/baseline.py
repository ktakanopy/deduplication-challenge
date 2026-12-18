import hashlib
import json
from pathlib import Path

from catalog.matching.laya import INSTRUCTIONS, LayaEntityVerifier, _candidates, comparable
from catalog.matching.splink import splink_record
from catalog.models import ProductText
from training.wdc import write_json


def _prompt(product: ProductText, options: dict[str, dict]) -> tuple[str, dict]:
    text = (
        f"Listing title: {product.title}\nDeclared brand: {product.brand or ''}\n"
        f"Listing description: {(product.description or '')[:850]}"
    )
    questions = {
        field: {
            "type": "choice",
            "instructions": INSTRUCTIONS[field],
            "criteria": dict.fromkeys(choices),
        }
        for field, choices in options.items()
        if len(choices) > 1
    }
    return text, questions


def _write_training_rows(path: Path, rows: list[dict], brands: list[str]) -> int:
    count = 0
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            product = ProductText(**row["input"])
            options = _candidates(product, brands)
            state, questions = _prompt(product, options)
            expected = {
                field: next(
                    (
                        label
                        for label, value in options[field].items()
                        if comparable(field, value) == comparable(field, row["labels"][field])
                    ),
                    None,
                )
                for field in questions
            }
            expected = {field: label for field, label in expected.items() if label is not None}
            if expected:
                print(
                    json.dumps(
                        {
                            "state": state,
                            "expected": expected,
                            "questions": {field: questions[field] for field in expected},
                        },
                        ensure_ascii=False,
                    ),
                    file=stream,
                )
                count += len(expected)
    return count


class LayaEntityExtractor:
    def __init__(self, checkpoint: Path, *, device: str = "cpu"):
        import laya

        self.brands = json.loads(
            (checkpoint / "entity-extraction.json").read_text(encoding="utf-8")
        )["training_brands"]
        self.agent = laya.load(str(checkpoint.resolve()), device=device, compile=False)

    def extract(self, product: ProductText) -> dict:
        options = _candidates(product, self.brands)
        state, questions = _prompt(product, options)
        answers = self.agent.predict_batch([state], questions)[0]["answers"] if questions else {}
        return {
            field: options[field][answers[field]["choice"]] if field in answers else None
            for field in options
        }


def extraction_metrics(rows: list[dict], predictions: list[dict]) -> dict:
    fields = {}
    for field in INSTRUCTIONS:
        pairs = [
            (comparable(field, row["labels"][field]), comparable(field, prediction[field]))
            for row, prediction in zip(rows, predictions, strict=True)
        ]
        fields[field] = {
            "correct": sum(expected is not None and expected == value for expected, value in pairs),
            "predicted": sum(value is not None for _, value in pairs),
            "labeled": sum(expected is not None for expected, _ in pairs),
        }
    return fields


def deterministic_entities(product: ProductText, offer_id: int) -> dict:
    record = splink_record(product, offer_id)
    return {
        "brand": record["brand"],
        "model_number": record["model_number"],
        "capacity_gb": record["capacity"],
    }


def compare_extractors(rows: list[dict], extractor: LayaEntityExtractor) -> dict:
    products = [ProductText(**row["input"]) for row in rows]
    deterministic = [
        deterministic_entities(product, row["offer_id"])
        for product, row in zip(products, rows, strict=True)
    ]
    tuned = [extractor.extract(product) for product in products]
    laya_metrics = extraction_metrics(rows, tuned)
    coverage = {
        field: {"available": 0, "labeled": counts["labeled"]}
        for field, counts in laya_metrics.items()
    }
    for row, product in zip(rows, products, strict=True):
        for field, options in _candidates(product, extractor.brands).items():
            expected = comparable(field, row["labels"][field])
            if expected is not None and any(
                comparable(field, option) == expected for option in options.values()
            ):
                coverage[field]["available"] += 1
    return {
        "deterministic": extraction_metrics(rows, deterministic),
        "laya": laya_metrics,
        "candidate_coverage": coverage,
        "predictions": {
            str(row["offer_id"]): guess for row, guess in zip(rows, tuned, strict=True)
        },
    }


def finetune_extractor(
    labels: Path, base: Path, output: Path, *, epochs: int = 6, device: str = "cpu"
) -> dict:
    from laya.train import TrainConfig, finetune

    rows = [json.loads(line) for line in labels.read_text(encoding="utf-8").splitlines() if line]
    splits = {
        name: [row for row in rows if row["split"] == name]
        for name in ("train", "validation", "test")
    }
    if not all(splits.values()) or len({row["product_group"] for row in rows}) != len(rows):
        raise ValueError("Expected three nonempty splits with one listing per product group")
    brands = sorted({row["labels"]["brand"] for row in splits["train"] if row["labels"]["brand"]})
    output.mkdir(parents=True)
    train_path, validation_path = output / "train.jsonl", output / "validation.jsonl"
    train_questions = _write_training_rows(train_path, splits["train"], brands)
    validation_questions = _write_training_rows(validation_path, splits["validation"], brands)
    checkpoint = output / "checkpoint"
    config = TrainConfig(
        epochs=epochs,
        freeze_encoder=True,
        loss="soft-ce",
        shuffle_options=("choice",),
        seed=17,
        calib_seed=17,
        head_lr=2e-4,
        micro_batch=8,
        grad_accum=2,
        max_len=512,
        head_max_len=256,
        eval_data=str(validation_path),
        log_every=25,
    )
    fit = finetune(str(train_path), str(base), str(checkpoint), config, device=device)
    fingerprint = hashlib.sha256(labels.read_bytes()).hexdigest()
    write_json(
        checkpoint / "entity-extraction.json",
        {
            "training_brands": brands,
            "labels_sha256": fingerprint,
        },
    )
    extractor = LayaEntityExtractor(checkpoint, device=device)
    report = {
        "labels_sha256": fingerprint,
        "epochs": epochs,
        "training_listings": len(splits["train"]),
        "train_questions": train_questions,
        "validation_questions": validation_questions,
        "epoch_loss": fit["epoch_loss"],
    }
    for name in ("validation", "test"):
        report[name] = compare_extractors(splits[name], extractor)
    write_json(output / "comparison.json", report)
    return report


def main() -> None:
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Compare deterministic and fine-tuned Laya extraction.")
    parser.add_argument(
        "--labels", type=Path, default=Path("training/entity-extraction-labels.jsonl")
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Laya verifier or multiple-choice checkpoint"
    )
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    args = parser.parse_args()
    with args.labels.open(encoding="utf-8") as stream:
        rows = [
            row for row in map(json.loads, filter(str.strip, stream)) if row["split"] == args.split
        ]
    if not rows:
        parser.error(f"No {args.split} listings in {args.labels}")
    checkpoint = args.checkpoint
    if checkpoint is None:
        verifier = Path("artifacts/laya-entity-verifier")
        checkpoint = next(
            (
                path
                for path in (verifier / "unfrozen/checkpoint", verifier / "checkpoint")
                if (path / "entity-verifier.json").is_file()
            ),
            Path("artifacts/laya-entity-extraction/checkpoint"),
        )
    if (checkpoint / "entity-verifier.json").is_file():
        from training.entities.verifier import compare_checkpoint

        extractor = LayaEntityVerifier(checkpoint)
        comparison = compare_checkpoint(rows, extractor)
        weights = ", ".join(
            f"{field} {settings['laya_weight']:.0%}"
            for field, settings in extractor.settings["policy"].items()
        )
        print(f"Verifier uses Laya and candidate rules ({weights} Laya weight).")
    else:
        comparison = compare_extractors(rows, LayaEntityExtractor(checkpoint))

    def rate(hits: int, total: int) -> str:
        return f"{hits}/{total} ({hits / total:.0%})" if total else "—"

    print(f"Extraction on {len(rows)} {args.split} listings")
    headings = (
        "Field",
        "Rules precision",
        "Rules recall",
        "Laya precision",
        "Laya recall",
        "Gold in Laya options",
    )
    print("  ".join(f"{heading:<16}" for heading in headings).rstrip())
    for field in INSTRUCTIONS:
        rules = comparison["deterministic"][field]
        laya = comparison["laya"][field]
        candidates = comparison["candidate_coverage"][field]
        values = (
            field,
            rate(rules["correct"], rules["predicted"]),
            rate(rules["correct"], rules["labeled"]),
            rate(laya["correct"], laya["predicted"]),
            rate(laya["correct"], laya["labeled"]),
            rate(candidates["available"], candidates["labeled"]),
        )
        print("  ".join(f"{value:<16}" for value in values).rstrip())


if __name__ == "__main__":
    main()
