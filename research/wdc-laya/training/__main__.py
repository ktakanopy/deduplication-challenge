import sqlite3
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path

import typer
from sqlalchemy.exc import SQLAlchemyError

from catalog.cli import (
    DEFAULT_LAYA_EXTRACTOR,
    DEFAULT_SPLINK_ARTIFACT,
    ScorerName,
    _artifact_fingerprint,
    _fail,
    emit,
    load_scorer,
)
from catalog.repository import CatalogError

app = typer.Typer(no_args_is_help=True)

ENTITY_TRAINING = Path("training")
ENTITY_LABELS = ENTITY_TRAINING / "entity-extraction-labels.jsonl"
ENTITY_HOLDOUT = ENTITY_TRAINING / "entity-extraction-wdc-holdout.jsonl"
ENTITY_EXTENSION = ENTITY_TRAINING / "entity-extraction-wdc-extension.jsonl"
ENTITY_SYNTHETIC = ENTITY_TRAINING / "entity-extraction-synthetic.jsonl"


class DevelopmentSize(StrEnum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


@app.command()
def fit_entities(
    output: Path = typer.Option(..., help="New directory for the checkpoint and evaluation."),
    data: Path = typer.Option(Path("80pair"), exists=True, file_okay=False),
    base: Path = typer.Option(DEFAULT_LAYA_EXTRACTOR, exists=True, file_okay=False),
    weak_limit: int = typer.Option(240, min=0, help="Maximum WDC questions with weak labels."),
) -> None:
    """Fine-tune Laya and benchmark the expanded entity extraction splits."""
    from training.entities.large import train_large

    try:
        train_large(
            ENTITY_LABELS,
            data,
            base,
            output,
            additional_labels=(ENTITY_HOLDOUT, ENTITY_SYNTHETIC),
            weak_limit=weak_limit,
        )
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        _fail(error)
    emit("entity_evaluation", output=str(output / "comparison.json"))


@app.command()
def fit_entity_epochs(
    output: Path = typer.Option(..., help="New directory for the best checkpoint and scores."),
    data: Path = typer.Option(Path("80pair"), exists=True, file_okay=False),
    base: Path = typer.Option(DEFAULT_LAYA_EXTRACTOR, exists=True, file_okay=False),
    epochs: int = typer.Option(6, min=1),
    weak_limit: int = typer.Option(4000, min=0, help="Maximum WDC questions with weak labels."),
) -> None:
    """Train Laya's head and select an epoch on the expanded real validation split."""
    from training.entities.epochs import train_head_epochs

    try:
        report = train_head_epochs(
            ENTITY_LABELS,
            (ENTITY_HOLDOUT, ENTITY_EXTENSION, ENTITY_SYNTHETIC),
            data,
            base,
            output,
            epochs=epochs,
            weak_limit=weak_limit,
        )
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        _fail(error)
    emit(
        "entity_evaluation", output=str(output / "comparison.json"), best_epoch=report["best_epoch"]
    )


@app.command()
def fit_entities_pave(
    train: Path = typer.Option(..., exists=True, dir_okay=False),
    test: Path = typer.Option(..., exists=True, dir_okay=False),
    output: Path = typer.Option(..., help="New directory for the full extractor and report."),
    data: Path = typer.Option(Path("80pair"), exists=True, file_okay=False),
    base: Path = typer.Option(Path("artifacts/laya-base"), exists=True, file_okay=False),
    baseline: Path = typer.Option(DEFAULT_LAYA_EXTRACTOR, exists=True, file_okay=False),
) -> None:
    """Train the full Laya extractor from human-annotated WDC-PAVE offers."""
    from training.entities.pave import fit_pave

    try:
        fit_pave(
            train,
            test,
            ENTITY_LABELS,
            (ENTITY_HOLDOUT, ENTITY_EXTENSION, ENTITY_SYNTHETIC),
            data,
            base,
            baseline,
            output,
        )
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        _fail(error)
    emit("entity_evaluation", output=str(output / "comparison.json"))


@app.command()
def wdc_audit(
    data: Path = typer.Option(Path("80pair"), file_okay=False),
    size: DevelopmentSize = typer.Option(DevelopmentSize.SMALL),
    output: Path | None = typer.Option(None),
) -> None:
    from training.wdc import audit_splits, write_json

    try:
        audit = audit_splits(data, size)
        if output is not None:
            write_json(output, audit)
    except (OSError, ValueError) as error:
        _fail(error)
    emit("wdc_audit", **audit)


@app.command()
def wdc_replay(
    db: Path = typer.Option(...),
    offers: Path = typer.Option(...),
    data: Path = typer.Option(Path("80pair"), file_okay=False),
) -> None:
    from training.wdc import make_philips_replay

    try:
        manifest = make_philips_replay(data, db, offers)
    except (OSError, ValueError, sqlite3.Error) as error:
        _fail(error)
    emit("wdc_replay", **manifest)


@app.command()
def fit_splink(
    output: Path = typer.Option(...),
    laya_extractor: Path = typer.Option(DEFAULT_LAYA_EXTRACTOR, exists=True, file_okay=False),
    data: Path = typer.Option(Path("80pair"), file_okay=False),
    size: DevelopmentSize = typer.Option(DevelopmentSize.SMALL),
    seed: int = typer.Option(17),
    limit: int | None = typer.Option(None, min=2),
) -> None:
    from training.fit_splink import train_splink

    try:
        result = train_splink(
            data, size, output, seed=seed, limit=limit, laya_checkpoint=laya_extractor
        )
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        _fail(error)
    emit("splink_artifact", **result)


@app.command()
def compare(
    artifact: Path = typer.Option(
        DEFAULT_SPLINK_ARTIFACT, "--artifact", "--splink-artifact", exists=True, dir_okay=False
    ),
    laya_extractor: Path = typer.Option(DEFAULT_LAYA_EXTRACTOR, exists=True, file_okay=False),
    output: Path = typer.Option(...),
    data: Path = typer.Option(Path("80pair"), file_okay=False),
    size: DevelopmentSize = typer.Option(DevelopmentSize.SMALL),
    unseen: int = typer.Option(100, help="Published scenario: 0, 50, or 100 percent unseen."),
    top_k: int = typer.Option(20, min=1, max=500),
    precision_target: float = typer.Option(0.99, min=0, max=1),
    min_validation_links: int = typer.Option(10, min=1),
    validation_limit: int | None = typer.Option(None, min=1),
    test_limit: int | None = typer.Option(None, min=1),
    seed: int = typer.Option(17),
) -> None:
    from training.evaluation import compare_models
    from training.wdc import write_json

    try:
        if output.exists():
            raise FileExistsError(f"Evaluation output already exists: {output}")
        results = compare_models(
            data=data,
            size=size,
            unseen=unseen,
            scorers={"splink": load_scorer(ScorerName.SPLINK, artifact, laya_extractor)},
            top_k=top_k,
            precision_target=precision_target,
            min_links=min_validation_links,
            seed=seed,
            validation_limit=validation_limit,
            test_limit=test_limit,
        )
        results["configuration"]["artifacts"] = {"splink": _artifact_fingerprint(artifact)}
        results["configuration"]["laya_extractor"] = str(laya_extractor)
        results["configuration"]["library_versions"]["laya"] = version("laya")
        write_json(output, results)
    except (
        OSError,
        ValueError,
        ImportError,
        RuntimeError,
        CatalogError,
        SQLAlchemyError,
        sqlite3.Error,
    ) as error:
        _fail(error)
    emit("evaluation", output=str(output))


if __name__ == "__main__":
    app()
