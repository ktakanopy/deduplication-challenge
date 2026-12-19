"""The balanced dataset, and the arithmetic of the comparison. No model is needed."""

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from evaluation import balanced, portuguese  # noqa: E402


@pytest.fixture(scope="module")
def pairs():
    return balanced.load_pairs()


def test_levels_have_about_the_same_size(pairs):
    sizes = pairs.groupby(["split", "level"]).size()
    full = balanced.PER_LEVEL
    # A level takes at most its share. A few are a little short: there are not enough pairs.
    for split in ["train", "valid"]:
        assert sizes[split].between(0.95 * full[split], full[split]).all()
    assert sizes["test"].between(full["test"] // 2, full["test"]).all()


def test_no_product_is_in_two_parts(pairs):
    assert (pairs.groupby("candidate_id")["split"].nunique() == 1).all()


def test_the_iphone_cases_are_never_trained_on(pairs):
    assert not set(pairs["candidate_id"]) & set(portuguese.load_siblings()["product_id"])


def candidates(expected, *rows):
    """One entry. Each row: candidate id, score of the model, score of the checking model."""
    return pd.DataFrame(
        {
            "entry": 1,
            "part": "test",
            "level": "x",
            "entry_name": "x",
            "expected_product_id": expected,
            "candidate_id": candidate,
            "candidate_name": str(candidate),
            "exact": False,
            "in S": True,
            "model": model,
            "check": check,
        }
        for candidate, model, check in rows
    )


def outcome(frame, threshold=0.5, **options):
    best = balanced.best_candidates(frame, ["S"], "model", **options)
    return balanced.outcomes(best, threshold).iloc[0]


def test_outcomes():
    assert outcome(candidates(10, (10, 0.9, 1.0), (11, 0.2, 1.0))) == "correct link"
    assert outcome(candidates(10, (10, 0.2, 1.0), (11, 0.9, 1.0))) == "wrong link"
    assert outcome(candidates(10, (10, 0.2, 1.0))) == "missed"
    assert outcome(candidates(None, (11, 0.9, 1.0))) == "wrong link"
    assert outcome(candidates(None, (11, 0.2, 1.0))) == "correct new"


def test_the_checking_model_can_stop_a_link():
    new_product = candidates(None, (11, 0.9, 0.1))
    assert outcome(new_product) == "wrong link"
    assert outcome(new_product, check="check") == "correct new"
