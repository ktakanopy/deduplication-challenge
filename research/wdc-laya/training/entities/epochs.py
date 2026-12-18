import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from catalog.matching.laya import LayaEntityVerifier, _score, _select
from catalog.models import ProductText
from training.entities.large import (
    _accuracy_for_indices,
    _cohort_indices,
    _training_brands,
    _write_training_questions,
    exact_accuracy,
)
from training.entities.verifier import _choose_policy, load_labeled_splits
from training.wdc import write_json

VALIDATION_FOLDS = 5
SEED = 17


def _cross_fitted_accuracy(rows: list[dict], scores: list[dict]) -> dict:
    """Score each validation offer with cutoffs fitted on the other four folds."""
    if len(rows) < VALIDATION_FOLDS:
        raise ValueError(
            f"Epoch selection requires at least {VALIDATION_FOLDS} real validation offers"
        )
    indices = list(range(len(rows)))
    Random(SEED).shuffle(indices)
    predictions = [{} for _ in rows]
    for fold in range(VALIDATION_FOLDS):
        held_out = indices[fold::VALIDATION_FOLDS]
        calibration = [i for i in indices if i not in held_out]
        policy = _choose_policy([rows[i] for i in calibration], [scores[i] for i in calibration])
        for i in held_out:
            predictions[i] = _select(scores[i], policy)
    return exact_accuracy(rows, predictions)


def train_head_epochs(
    labels: Path,
    additional_labels: tuple[Path, ...],
    data: Path,
    base: Path,
    output: Path,
    *,
    epochs: int,
    weak_limit: int,
) -> dict:
    """Save the head checkpoint with the highest real validation exact match, then test it."""
    import laya
    import torch
    from laya.common import uses_parallel_layout
    from laya.train import (
        TrainConfig,
        items_from_rows,
        load_checkpoint,
        read_data,
        save_checkpoint,
        train_model,
        update_budget_message,
    )

    config = TrainConfig(
        epochs=epochs,
        freeze_encoder=True,
        loss="soft-ce",
        seed=SEED,
        calib_frac=0,
        head_lr=5e-5,
        micro_batch=16,
        grad_accum=2,
        max_len=224,
        head_max_len=112,
        log_every=20,
    )
    config.validate()
    splits = load_labeled_splits(labels, additional_labels)
    validation = [row for row in splits["validation"] if row.get("cohort") != "synthetic"]
    products = [ProductText(**row["input"]) for row in validation]
    brands = _training_brands(splits["train"])
    hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (labels, *additional_labels)
    }
    output.mkdir(parents=True)
    train, sizes = _write_training_questions(data, splits, brands, output, weak_limit)
    model, tokenizer, checkpoint_config = load_checkpoint(str(base.resolve()))
    training_config = asdict(config)
    checkpoint_config.update(
        max_len=config.max_len,
        head_max_len=config.head_max_len,
        temperature=[1.0, 1.0, 1.0],
        training={"fine_tuned_from_checkpoint": str(base), "laya_train": training_config},
    )
    checkpoint_config.pop("temperature_by_options", None)
    items, skipped = items_from_rows(
        tokenizer, read_data(str(train)), config.max_len, config.head_max_len
    )
    sizes.update(
        train_questions=len(items), skipped_questions=skipped, real_validation=len(validation)
    )
    print(update_budget_message(len(items), config), flush=True)
    history = []
    best_epoch = 0
    best_correct = -1
    checkpoint = output / "checkpoint"
    device = torch.device("cpu")

    with TemporaryDirectory(dir=output) as work_dir:
        def validate(epoch_index: int, loss: float | None) -> None:
            nonlocal best_epoch, best_correct
            epoch = epoch_index + 1
            candidate = Path(work_dir) / f"epoch-{epoch}"
            # Score the serialized weights through the same inference path used by the catalog.
            checkpoint_config["training"]["epochs_completed"] = epoch
            save_checkpoint(model, tokenizer, checkpoint_config, str(candidate))
            agent = laya.load(str(candidate.resolve()), device="cpu", compile=False)
            scores = _score(agent, products, brands)
            del agent
            cross_fitted = _cross_fitted_accuracy(validation, scores)
            policy = _choose_policy(validation, scores)
            fitted = exact_accuracy(validation, [_select(score, policy) for score in scores])
            record = {
                "epoch": epoch,
                "loss": loss,
                "validation_cross_fitted": cross_fitted,
                "validation_fitted": fitted,
                "policy": policy,
            }
            history.append(record)
            correct = cross_fitted["all_fields"]["correct"]
            if epoch and correct > best_correct:
                best_epoch, best_correct = epoch, correct
            with (output / "epochs.jsonl").open("a", encoding="utf-8") as stream:
                print(json.dumps(record), file=stream)
            print(f"Epoch {epoch}: {correct}/{len(validation)} exact on validation", flush=True)

        validate(-1, None)
        train_model(
            model, tokenizer, items, config, device, config.max_len, config.head_max_len,
            on_epoch_end=validate, parallel=uses_parallel_layout(checkpoint_config),
        )
        best = history[best_epoch]
        winner = Path(work_dir) / f"epoch-{best_epoch}"
        write_json(
            winner / "entity-verifier.json",
            {"brands": brands, "policy": best["policy"], "labels_sha256": hashes},
        )
        winner.rename(checkpoint)

    model = None
    print(f"Selected epoch {best_epoch}. Evaluating the held-out test set.", flush=True)
    test = splits["test"]
    extractor = LayaEntityVerifier(checkpoint)
    predictions = extractor.extract_many([ProductText(**row["input"]) for row in test])
    cohorts = _cohort_indices(test)
    cohorts["wdc_all"] = [i for i, row in enumerate(test) if row.get("cohort") != "synthetic"]
    report = {
        "labels_sha256": hashes,
        "train_questions_sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
        "warm_start": str(base),
        "checkpoint": str(checkpoint),
        "training": training_config,
        "sizes": sizes,
        "validation_folds": VALIDATION_FOLDS,
        "best_epoch": best_epoch,
        "epochs": history,
        "test": {
            "all": exact_accuracy(test, predictions),
            **{
                name: _accuracy_for_indices(test, predictions, ids) for name, ids in cohorts.items()
            },
        },
    }
    write_json(output / "comparison.json", report)
    return report
