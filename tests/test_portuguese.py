"""The Portuguese test's own arithmetic, on a small made-up table. No model is needed."""

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from evaluation import portuguese  # noqa: E402


def table(candidates):
    """Entry 1 belongs to product 10. Each candidate: id, rank, Splink score, other score."""
    return pd.DataFrame(
        [
            {
                "entry": 1,
                "expected_product_id": 10,
                "candidate_id": candidate,
                "candidate_name": str(candidate),
                "exact": False,
                "conflict": conflict,
                "rank S": rank,
                "Splink": splink,
                "other": other,
            }
            for candidate, rank, splink, other, conflict in candidates
        ]
    )


def outcome(scores, **options):
    return portuguese.decide(scores, ["S"], **options)["outcome"].iloc[0]


def test_hiding_the_right_product_lets_the_next_candidate_in():
    scores = table([(10, 1, 0.1, 0.9, False), *((i, i, 0.1, 0.1, False) for i in range(2, 7))])
    assert 6 not in set(portuguese.shortlist(scores, ["S"])["candidate_id"])
    assert set(portuguese.shortlist(scores, ["S"], hidden=True)["candidate_id"]) == {2, 3, 4, 5, 6}


def test_second_opinion_only_acts_when_splink_does_not_link():
    unsure = table([(10, 1, 0.3, 0.9, False), (11, 2, 0.1, 0.2, False)])
    assert outcome(unsure) == "review"
    assert outcome(unsure, second="other", threshold=0.8) == "correct link"
    sure = table([(10, 1, 0.1, 0.9, False), (11, 2, 0.8, 0.2, False)])
    assert outcome(sure, second="other", threshold=0.8) == "wrong link"


def test_second_opinion_respects_a_brand_or_number_conflict():
    scores = table([(11, 1, 0.01, 0.99, True), (10, 2, 0.01, 0.5, False)])
    assert outcome(scores, second="other", threshold=0.8) == "duplicate created"


def test_any_link_is_wrong_when_the_right_product_is_hidden():
    scores = table([(10, 1, 0.1, 0.9, False), (11, 2, 0.1, 0.85, False)])
    assert outcome(scores, second="other", threshold=0.8, hidden=True) == "wrong link"
    assert outcome(scores, second="other", threshold=0.88, hidden=True) == "correct new"


def test_threshold_stays_above_the_best_wrong_link():
    scores = table([(10, 1, 0.1, 0.9, False), (11, 2, 0.1, 0.6, False)])
    assert portuguese.choose_threshold(scores, ["S"], "other") == 0.9


def test_check_sends_a_splink_link_to_review_when_the_model_disagrees():
    scores = table([(10, 1, 0.99, 0.4, False)])
    assert outcome(scores) == "correct link"
    assert outcome(scores, check="other") == "review"
