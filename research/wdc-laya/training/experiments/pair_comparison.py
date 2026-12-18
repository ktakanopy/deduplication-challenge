from collections import defaultdict
from pathlib import Path

from catalog.matching.base import score_candidates
from catalog.matching.normalization import first_conflict, variant_evidence
from catalog.matching.splink import SplinkScorer
from training.experiments.pair_scorer import LayaScorer
from training.wdc import (
    WdcPair,
    development_splits,
    filtered_test,
    sample_pairs,
    test_split,
)


def _match_counts(scores: list[float], labels: list[int], cutoff: float) -> tuple[int, int]:
    predicted = [label for score, label in zip(scores, labels, strict=True) if score >= cutoff]
    return sum(predicted), len(predicted)


def _validation_cutoff(scores: list[float], labels: list[int]) -> float:
    positives = sum(labels)

    def f1(cutoff: float) -> tuple[float, float]:
        correct, predicted = _match_counts(scores, labels, cutoff)
        return 2 * correct / (predicted + positives), cutoff

    return max(set(scores), key=f1)


def _splink_scores(scorer: SplinkScorer, pairs: list[WdcPair]) -> list[float]:
    groups: dict[int, dict[int, WdcPair]] = defaultdict(dict)
    for pair in pairs:
        groups[pair.left.id][pair.right.id] = pair

    scores = {}
    for left_id, group in groups.items():
        offer = next(iter(group.values())).left.product
        candidates = [pair.right.to_catalog_product() for pair in group.values()]
        for result in score_candidates(scorer, offer, candidates):
            scores[left_id, result.product_id] = result.score
    return [scores[pair.left.id, pair.right.id] for pair in pairs]


def _laya_failure_examples(pairs: list[WdcPair], scores: list[float], cutoff: float) -> list[dict]:
    def false_match_priority(entry: tuple[WdcPair, float]) -> tuple[bool, bool, float]:
        pair, score = entry
        conflict = first_conflict(
            variant_evidence(pair.left.product), variant_evidence(pair.right.product)
        )
        return pair.hard_negative, conflict is not None, score

    scored_pairs = list(zip(pairs, scores, strict=True))
    false_matches = sorted(
        ((pair, score) for pair, score in scored_pairs if not pair.label and score >= cutoff),
        key=false_match_priority,
        reverse=True,
    )
    missed_matches = sorted(
        ((pair, score) for pair, score in scored_pairs if pair.label and score < cutoff),
        key=lambda entry: entry[1],
    )
    return [
        {
            "offer_ids": [pair.left.id, pair.right.id],
            "titles": [pair.left.product.title, pair.right.product.title],
            "expected_match": bool(pair.label),
            "hard_negative": pair.hard_negative,
            "score": score,
        }
        for pair, score in false_matches[:2] + missed_matches[:2]
    ]


def compare_labeled_pairs(
    data: Path,
    laya_checkpoints: dict[str, Path],
    splink_artifact: Path,
    *,
    size: str,
    unseen: int,
    seed: int,
) -> dict:
    train, validation = development_splits(data, size)
    test = filtered_test(test_split(data, unseen), train, validation)
    validation_pairs = sample_pairs(validation, 256, seed)
    test_pairs = sample_pairs(test, 256, seed)
    validation_labels = [pair.label for pair in validation_pairs]
    test_labels = [pair.label for pair in test_pairs]
    test_positives = sum(test_labels)
    pairs = validation_pairs + test_pairs
    split_at = len(validation_pairs)

    def evaluate(scores: list[float]) -> dict:
        cutoff = _validation_cutoff(scores[:split_at], validation_labels)
        correct, predicted = _match_counts(scores[split_at:], test_labels, cutoff)
        return {
            "cutoff": cutoff,
            "correct_matches": correct,
            "predicted_matches": predicted,
            "precision": correct / predicted if predicted else None,
            "recall": correct / test_positives,
        }

    laya_pairs = [(pair.left.product, pair.right.product) for pair in pairs]
    models = {}
    for name, checkpoint in laya_checkpoints.items():
        scorer = LayaScorer(checkpoint, device="cpu")
        scores = scorer.probabilities(laya_pairs)
        metrics = evaluate(scores)
        if name == "laya":
            metrics["failure_examples"] = _laya_failure_examples(
                test_pairs, scores[split_at:], metrics["cutoff"]
            )
        models[name] = metrics
        del scorer
    splink = SplinkScorer(splink_artifact)
    try:
        models["splink"] = evaluate(_splink_scores(splink, pairs))
    finally:
        splink.connection.close()

    return {
        "validation_pairs": len(validation_pairs),
        "test_pairs": len(test_pairs),
        "test_matches": test_positives,
        "models": models,
    }
