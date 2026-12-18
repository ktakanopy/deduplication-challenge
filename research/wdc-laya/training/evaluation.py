import math
import platform
import random
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import closing
from dataclasses import asdict, dataclass
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from catalog.demo import encode_offers, seed_catalog
from catalog.matching.base import PairScorer, score_candidates
from catalog.matching.normalization import IDENTITY_VERSION, variant_evidence
from catalog.matching.policy import Policy
from catalog.matching.retrieval import CandidateIndex
from catalog.models import Action, CandidateScore, CatalogProduct, SellerOffer, Status
from catalog.repository import CatalogRepository
from catalog.service import ingest_offers, score_shortlist
from training.wdc import (
    WdcOffer,
    WdcSplit,
    development_splits,
    filtered_test,
    test_split,
)


@dataclass(frozen=True, slots=True)
class Case:
    offer_id: int
    cluster_id: int
    offer: SellerOffer
    gold_product_id: int | None


@dataclass(frozen=True, slots=True)
class Workload:
    seeds: list[WdcOffer]
    incoming: list[Case]


@dataclass(frozen=True, slots=True)
class FrozenCase:
    case: Case
    candidates: list[CatalogProduct]
    includes_hard_negative: bool
    retrieval_elapsed_ms: float


@dataclass(frozen=True, slots=True)
class ScoredCase:
    frozen: FrozenCase
    scores: list[CandidateScore]
    scoring_elapsed_ms: float


def make_workload(split: WdcSplit, seed: int, max_offers: int | None) -> Workload:
    by_cluster: dict[int, list[WdcOffer]] = defaultdict(list)
    for offer in sorted(split.records.values(), key=lambda item: item.id):
        by_cluster[offer.cluster_id].append(offer)
    cluster_ids = sorted(by_cluster)
    rng = random.Random(seed)
    rng.shuffle(cluster_ids)

    seeds = []
    cases = []
    for position, cluster_id in enumerate(cluster_ids):
        offers = by_cluster[cluster_id]
        gold = None
        if position % 5 != 0:
            seed_offer, *offers = offers
            seeds.append(seed_offer)
            gold = seed_offer.id
        for offer in offers:
            cases.append(Case(offer.id, cluster_id, offer.to_seller_offer(), gold))
    rng.shuffle(cases)
    if not cases:
        raise ValueError("WDC split did not produce incoming offers")
    return Workload(seeds, cases[:max_offers])


def freeze_shortlists(
    workload: Workload, split: WdcSplit, max_k: int, scoring_k: int
) -> tuple[list[FrozenCase], dict]:
    products = {record.id: record.to_catalog_product() for record in workload.seeds}
    hard_pairs = {pair.key for pair in split.pairs if pair.hard_negative and pair.label == 0}
    observations = []
    frozen = []
    with CandidateIndex(":memory:") as index:
        index.rebuild(products.values())
        for case in workload.incoming:
            start = perf_counter()
            ids = index.retrieve(case.offer, max_k)
            elapsed = (perf_counter() - start) * 1000
            observations.append((case.gold_product_id, ids, elapsed))
            candidate_ids = ids[:scoring_k]
            includes_hard_negative = any(
                (min(case.offer_id, candidate_id), max(case.offer_id, candidate_id)) in hard_pairs
                for candidate_id in candidate_ids
            )
            frozen.append(
                FrozenCase(
                    case,
                    [products[item] for item in candidate_ids],
                    includes_hard_negative,
                    elapsed,
                )
            )

    measures = {}
    existing = sum(gold is not None for gold, _, _ in observations)
    for k in sorted({5, 10, 20, scoring_k}):
        hits = sum(gold is not None and gold in ids[:k] for gold, ids, _ in observations)
        measures[str(k)] = {
            "recall": _rate(hits, existing),
            "retrieved_true": hits,
            "existing_variant_offers": existing,
            "pairs_per_offer": mean(min(k, len(ids)) for _, ids, _ in observations),
        }
    return frozen, {
        "offers": len(observations),
        "recall_at_k": measures,
        "timing_query_limit": max_k,
        "query_latency": _latencies([elapsed for _, _, elapsed in observations]),
    }


def _measure_scores(
    scorer: PairScorer, rows: Sequence[FrozenCase], *, apply_variant_filter: bool = True
) -> list[ScoredCase]:
    results = []
    score = score_shortlist if apply_variant_filter else score_candidates
    for row in rows:
        start = perf_counter()
        scores = score(scorer, row.case.offer, row.candidates)
        results.append(ScoredCase(row, scores, (perf_counter() - start) * 1000))
    return results


def choose_policy(
    rows: list[ScoredCase], target: float, min_links: int, *, policy_type: type[Policy] = Policy
) -> tuple[Policy, dict]:
    permissive = policy_type(cutoff=0, margin=0)
    proposals = []
    for row in rows:
        case = row.frozen.case
        decision = permissive.decide(case.offer, row.frozen.candidates, row.scores)
        if decision.action is Action.LINK:
            best, *scores = sorted((score.score for score in row.scores), reverse=True)
            gap = best - scores[0] if scores else math.inf
            proposals.append((best, gap, decision.product_id == case.gold_product_id))

    best_policy = policy_type(allow_links=False)
    best_outcome = (0, 0.0, 0.0, 0.0)
    best_supported = (0.0, 0, 0)
    for margin in (0, 0.025, 0.05, 0.1, 0.15):
        eligible = sorted((item for item in proposals if item[1] >= margin), reverse=True)
        correct = attempted = 0
        for cutoff, group in groupby(eligible, key=lambda item: item[0]):
            for _, _, matched in group:
                correct += matched
                attempted += 1
            precision = correct / attempted
            outcome = (correct, precision, -margin, cutoff)
            if attempted >= min_links:
                best_supported = max(best_supported, (precision, correct, attempted))
                if precision >= target and outcome > best_outcome:
                    best_outcome = outcome
                    best_policy = policy_type(cutoff=cutoff, margin=margin)
    precision, correct, attempts = best_supported
    return best_policy, {
        "eligible_link_proposals": len(proposals),
        "best_precision_at_minimum_support": precision if attempts else None,
        "correct_at_best_precision": correct,
        "links_at_best_precision": attempts,
    }


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _latencies(milliseconds: list[float]) -> dict:
    if not milliseconds:
        return {"p50_ms": None, "p95_ms": None}
    milliseconds = sorted(milliseconds)
    return {
        "p50_ms": round(median(milliseconds), 3),
        "p95_ms": round(milliseconds[math.ceil(len(milliseconds) * 0.95) - 1], 3),
    }


def _metrics(rows: list[ScoredCase], policy: Policy) -> dict:
    existing = retrieved = auto_links = correct = skipped = creates = scored_pairs = 0
    scored_true = unique_top_1_hits = 0
    elapsed = []
    for row in rows:
        case = row.frozen.case
        existing += case.gold_product_id is not None
        retrieved += any(product.id == case.gold_product_id for product in row.frozen.candidates)
        if any(score.product_id == case.gold_product_id for score in row.scores):
            scored_true += 1
            best_score = max(score.score for score in row.scores)
            leaders = [score.product_id for score in row.scores if score.score == best_score]
            unique_top_1_hits += leaders == [case.gold_product_id]
        decision = policy.decide(case.offer, row.frozen.candidates, row.scores)
        auto_links += decision.action is Action.LINK
        correct += decision.action is Action.LINK and decision.product_id == case.gold_product_id
        skipped += decision.action is Action.SKIP
        creates += decision.action is Action.CREATE
        scored_pairs += len(row.scores)
        elapsed.append(row.scoring_elapsed_ms)
    return {
        "offers": len(rows),
        "existing_variant_offers": existing,
        "true_variant_retrieved": retrieved,
        "true_variant_scored": scored_true,
        "unique_top_1_hits": unique_top_1_hits,
        "unique_top_1_accuracy_given_scored_true": _rate(unique_top_1_hits, scored_true),
        "auto_links": auto_links,
        "correct_auto_links": correct,
        "auto_link_precision": _rate(correct, auto_links),
        "auto_link_recall": _rate(correct, existing),
        "recall_given_retrieval": _rate(correct, retrieved),
        "skips": skipped,
        "skip_rate": _rate(skipped, len(rows)),
        "create_decisions": creates,
        "scored_pairs": scored_pairs,
        "scoring_latency": _latencies(elapsed),
    }


def _replay(workload: Workload, scorer: PairScorer, policy: Policy, top_k: int) -> dict:
    by_product = {product.id: product.cluster_id for product in workload.seeds}
    clusters = set(by_product.values())
    expected_links = {
        (product.to_seller_offer().seller_id, product.cluster_id) for product in workload.seeds
    }
    expected_links.update((case.offer.seller_id, case.cluster_id) for case in workload.incoming)
    merges = duplicates = 0
    counts: Counter[str] = Counter()
    with tempfile.TemporaryDirectory(prefix="catalog-replay-") as temporary:
        db = Path(temporary) / "catalog.db"
        seed_catalog(
            db,
            [offer.to_catalog_product() for offer in workload.seeds],
            [(offer.id, offer.to_seller_offer().seller_id) for offer in workload.seeds],
        )
        with CatalogRepository(db) as repository, CandidateIndex(":memory:") as index:
            index.rebuild(repository.all_products())
            offers = encode_offers([case.offer for case in workload.incoming])
            start = perf_counter()
            results = ingest_offers(offers, repository, index, scorer, policy, top_k)
            for case, result in zip(workload.incoming, results, strict=True):
                counts[result.status] += 1
                if result.status is Status.CREATED:
                    duplicates += case.cluster_id in clusters
                    by_product[result.product_id] = case.cluster_id
                    clusters.add(case.cluster_id)
                elif result.product_id is not None:
                    merges += by_product[result.product_id] != case.cluster_id
            elapsed = (perf_counter() - start) * 1000
        with closing(sqlite3.connect(db)) as connection:
            links = connection.execute(
                "SELECT seller_id, product_id FROM product_sellers"
            ).fetchall()
            products = connection.execute("SELECT COUNT(*) FROM products").fetchone()[0]
    actual_links = {(seller, by_product[product]) for seller, product in links}
    return {
        "offers": len(workload.incoming),
        "incorrect_merge_decisions": merges,
        "duplicate_products_created": duplicates,
        "incorrect_seller_links": sum(
            (seller, by_product[product]) not in expected_links for seller, product in links
        ),
        "missing_seller_links": len(expected_links - actual_links),
        "products": products,
        "seller_links": len(links),
        "outcomes": dict(counts),
        "elapsed_ms": round(elapsed, 3),
    }


def compare_models(
    *,
    data: Path,
    size: str,
    unseen: int,
    scorers: dict[str, PairScorer],
    top_k: int,
    precision_target: float,
    min_links: int,
    seed: int,
    validation_limit: int | None,
    test_limit: int | None,
) -> dict:
    train, validation = development_splits(data, size)
    raw_test = test_split(data, unseen)
    test = filtered_test(raw_test, train, validation)
    seen_clusters = train.cluster_ids | validation.cluster_ids
    validation_workload = make_workload(validation, seed, validation_limit)
    test_workload = make_workload(test, seed, test_limit)
    max_k = max(top_k, 20)
    validation_rows, _ = freeze_shortlists(validation_workload, validation, max_k, top_k)
    test_rows, retrieval = freeze_shortlists(test_workload, test, max_k, top_k)
    comparisons = {}
    for name, scorer in scorers.items():
        print(f"Evaluating {name} on catalog shortlists and replay.", file=sys.stderr, flush=True)
        validated = _measure_scores(scorer, validation_rows)
        policy, gate = choose_policy(validated, precision_target, min_links)
        held_out = _measure_scores(scorer, test_rows)
        slices = {
            "hard_negative_shortlist": [
                row for row in held_out if row.frozen.includes_hard_negative
            ],
            "insufficient_identity": [
                row
                for row in held_out
                if not variant_evidence(row.frozen.case.offer).enough_for_creation
            ],
            "seen_clusters": [
                row for row in held_out if row.frozen.case.cluster_id in seen_clusters
            ],
            "unseen_clusters": [
                row for row in held_out if row.frozen.case.cluster_id not in seen_clusters
            ],
        }
        test_metrics = _metrics(held_out, policy)
        comparison = {
            "policy": asdict(policy),
            "device": getattr(scorer, "device", "cpu"),
            "validation": _metrics(validated, policy),
            "validation_gate": gate,
            "frozen_test": test_metrics,
            "frozen_test_slices": {label: _metrics(rows, policy) for label, rows in slices.items()},
            "replay": _replay(test_workload, scorer, policy, top_k),
        }
        if hasattr(scorer, "serializer_version"):
            comparison["serializer_version"] = scorer.serializer_version
        comparisons[name] = comparison
        print(
            f"{name}: top-1 {test_metrics['unique_top_1_hits']}/"
            f"{test_metrics['true_variant_scored']}; held-out auto-links "
            f"{test_metrics['auto_links']}.",
            file=sys.stderr,
            flush=True,
        )

    return {
        "configuration": {
            "development_size": size,
            "test_unseen_percent": unseen,
            "seed": seed,
            "top_k": top_k,
            "identity_version": IDENTITY_VERSION,
            "precision_target": precision_target,
            "min_validation_links": min_links,
            "validation_offer_limit": validation_limit,
            "test_offer_limit": test_limit,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "library_versions": {
                name: version(name.split("_", 1)[0]) for name in scorers if name != "rules"
            },
        },
        "data": {
            "train": train.manifest(),
            "validation": validation.manifest(),
            "test_published": raw_test.manifest(),
            "test_filtered": test.manifest(),
            "test_pairs_removed_for_development_offer_overlap": len(raw_test.pairs)
            - len(test.pairs),
            "labels": "verified WDC cluster identity proxy with synthetic sellers",
            "validation_seed_product_ids": [offer.id for offer in validation_workload.seeds],
            "test_seed_product_ids": [offer.id for offer in test_workload.seeds],
            "validation_offer_ids": [case.offer_id for case in validation_workload.incoming],
            "test_offer_ids": [case.offer_id for case in test_workload.incoming],
        },
        "retrieval": retrieval,
        "scorers": comparisons,
    }
