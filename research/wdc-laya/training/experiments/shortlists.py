from catalog.models import CatalogProduct, SellerOffer
from catalog.service import scoring_candidates
from training.evaluation import freeze_shortlists, make_workload
from training.wdc import WdcSplit


def shortlist_pairs(
    split: WdcSplit, seed: int, top_k: int
) -> list[tuple[SellerOffer, CatalogProduct, bool]]:
    workload = make_workload(split, seed, None)
    rows, _ = freeze_shortlists(workload, split, top_k, top_k)
    examples = []
    for row in rows:
        case = row.case
        candidates = scoring_candidates(case.offer, row.candidates)
        positives = [p for p in candidates if p.id == case.gold_product_id]
        negatives = [p for p in candidates if p.id != case.gold_product_id][:3]
        examples.extend((case.offer, candidate, True) for candidate in positives)
        examples.extend((case.offer, candidate, False) for candidate in negatives)
    return examples
