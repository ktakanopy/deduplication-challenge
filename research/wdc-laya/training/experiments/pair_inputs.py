from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

from catalog.matching.policy import Policy
from catalog.models import CandidateScore, CatalogProduct, MatchDecision, ProductText
from catalog.service import scoring_candidates
from training.evaluation import (
    ScoredCase,
    _measure_scores,
    _metrics,
    choose_policy,
    freeze_shortlists,
    make_workload,
)
from training.experiments.pair_scorer import LayaScorer
from training.wdc import development_splits, filtered_test, test_split


class _ScoreOnlyPolicy(Policy):
    def decide(
        self,
        offer: ProductText,
        candidates: Sequence[CatalogProduct],
        scores: Sequence[CandidateScore],
    ) -> MatchDecision:
        return self._ranked_link(scores)


def _apply_variant_filter(rows: list[ScoredCase]) -> list[ScoredCase]:
    filtered = []
    for row in rows:
        candidates = scoring_candidates(row.frozen.case.offer, row.frozen.candidates)
        eligible = {candidate.id for candidate in candidates}
        filtered.append(replace(row, scores=[s for s in row.scores if s.product_id in eligible]))
    return filtered


def compare_laya_inputs(data: Path, checkpoints: dict[str, Path]) -> dict:
    seed, top_k = 17, 10
    validation_limit, test_limit = 180, 160
    precision_target, min_links = 0.99, 10
    train, validation = development_splits(data, "small")
    test = filtered_test(test_split(data, 100), train, validation)
    validation_workload = make_workload(validation, seed, validation_limit)
    test_workload = make_workload(test, seed, test_limit)
    validation_rows, _ = freeze_shortlists(validation_workload, validation, top_k, top_k)
    test_rows, retrieval = freeze_shortlists(test_workload, test, top_k, top_k)

    models = {}
    for name, checkpoint in checkpoints.items():
        print(f"Scoring the same BM25 candidates with {name}.", flush=True)
        scorer = LayaScorer(checkpoint, device="cpu")
        validated = _measure_scores(scorer, validation_rows, apply_variant_filter=False)
        held_out = _measure_scores(scorer, test_rows, apply_variant_filter=False)
        comparisons = {}
        for condition, trial_validation, trial_test, policy_type in (
            ("score_only", validated, held_out, _ScoreOnlyPolicy),
            (
                "variant_rules",
                _apply_variant_filter(validated),
                _apply_variant_filter(held_out),
                Policy,
            ),
        ):
            policy, gate = choose_policy(
                trial_validation, precision_target, min_links, policy_type=policy_type
            )
            metrics = _metrics(trial_test, policy)
            metrics.pop("scoring_latency")
            comparisons[condition] = {
                "policy": asdict(policy),
                "validation_gate": gate,
                "held_out": metrics,
            }
        models[name] = {
            "checkpoint": str(checkpoint),
            "serializer_version": scorer.serializer_version,
            **comparisons,
        }
        del scorer

    return {
        "configuration": {
            "size": "small",
            "unseen": 100,
            "seed": seed,
            "top_k": top_k,
            "precision_target": precision_target,
            "min_validation_links": min_links,
            "validation_offers": validation_limit,
            "held_out_offers": test_limit,
        },
        "data": {
            "train": train.manifest(),
            "validation": validation.manifest(),
            "test": test.manifest(),
        },
        "retrieval": retrieval,
        "models": models,
    }
