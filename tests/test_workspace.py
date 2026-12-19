"""The app's working copy of the catalog, and its hard cases. No Streamlit and no model."""

import hashlib
from pathlib import Path

import pytest

pytest.importorskip("pandas")

from hard_cases import GROUPS, Case, load_cases, random_case, verdict  # noqa: E402
from workspace import Workspace  # noqa: E402

from catalog.consolidate import Result, SellerEntry  # noqa: E402
from catalog.matcher import make_matcher  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "catalog.db"


@pytest.fixture(scope="module")
def splink():
    return make_matcher("splink", ROOT / "artifacts" / "matcher.json")


@pytest.fixture
def workspace():
    return Workspace(SOURCE)


def entry(name, brand="Apple", category="Electronics", seller="Demo", id="d-1"):
    return SellerEntry(Id=id, SellerName=seller, Name=name, Brand=brand, Category=category)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_analysis_shows_the_candidates_and_writes_nothing(workspace, splink):
    run = workspace.analyse(entry("Apple iPhone 15 Pro Max"), "tfidf", "splink", splink)
    assert not run.written
    assert run.before == run.after == workspace.original
    similarities = [c.similarity for c in run.result.candidates]
    assert len(similarities) == 5 and similarities == sorted(similarities, reverse=True)
    assert run.thresholds == (splink.link_threshold, splink.new_threshold)


def test_exact_name_is_decided_without_candidates(workspace, splink):
    run = workspace.analyse(entry("iPhone  15 PRO"), "tfidf", "splink", splink)
    assert run.result.status == "LINKED" and run.result.candidates == []
    assert [p.id for p in run.exact] == [3]


def test_inserting_a_new_product_writes_one_product_and_one_link(workspace, splink):
    run = workspace.insert(entry("Security Test Product", None, "Misc"), "tfidf", "splink", splink)
    assert run.result.status == "CREATED"
    assert run.after["Product"] == run.before["Product"] + 1
    assert run.after["SellerProduct"] == run.before["SellerProduct"] + 1
    assert workspace.changed == {run.result.product_id: "created"}
    created = workspace.table().set_index("id").loc[run.result.product_id]
    assert (created["name"], created["sellers"]) == ("Security Test Product", 1)
    assert workspace.sellers(run.result.product_id)["seller"].tolist() == ["Demo"]


def test_inserting_the_same_seller_id_twice_writes_once(workspace, splink):
    workspace.insert(entry("Security Test Product", None, "Misc"), "tfidf", "splink", splink)
    again = workspace.insert(
        entry("Security Test Product", None, "Misc"), "tfidf", "splink", splink
    )
    assert again.result.status == "ALREADY_LINKED"
    assert again.after == again.before


def test_a_new_product_is_found_by_the_next_search(workspace, splink):
    created = workspace.insert(
        entry("Quantum Widget 9000", None, "Misc"), "tfidf", "splink", splink
    )
    second = workspace.analyse(
        entry("Quantum Widget 9001", None, "Misc", id="d-2"), "tfidf", "splink", splink
    )
    assert created.result.product_id in [c.product.id for c in second.result.candidates]


def test_reset_gives_back_the_original_catalog(workspace, splink):
    workspace.insert(entry("Security Test Product", None, "Misc"), "tfidf", "splink", splink)
    workspace.reset()
    assert workspace.counts() == workspace.original
    assert workspace.log == [] and workspace.changed == {}


def test_the_real_catalog_file_is_never_touched(splink):
    before = digest(SOURCE)
    workspace = Workspace(SOURCE)
    workspace.insert(entry("Security Test Product", None, "Misc"), "tfidf", "splink", splink)
    assert digest(SOURCE) == before


# --- Hard cases -------------------------------------------------------------------------------


def test_hard_cases_cover_the_four_kinds_and_the_catalog_products_exist(workspace):
    products = workspace.products()
    cases = load_cases(products)
    assert {c.group for c in cases} == set(GROUPS)
    looks = (ROOT / "evaluation/data/judge/sibling_products.tsv").read_text().count("\n") - 1
    names = (ROOT / "evaluation/data/portuguese_cases.jsonl").read_text().count("\n")
    assert len(cases) == looks + names  # the 70 look-alikes and every Portuguese name
    assert all(c.product_id in products for c in cases)
    assert all(c.is_new for c in cases if c.group in ("number", "word"))
    assert not any(c.is_new for c in cases if c.group in ("same", "portuguese"))
    assert random_case(cases, "number").group == "number"


@pytest.mark.parametrize(
    ("is_new", "status", "product_id", "expected"),
    [
        (True, "CREATED", 7, "right"),
        (True, "LINKED", 3, "wrong"),
        (False, "LINKED", 3, "right"),
        (False, "LINKED", 4, "wrong"),
        (False, "CREATED", 7, "missed"),
        (True, "NEEDS_REVIEW", 3, "review"),
    ],
)
def test_verdict(is_new, status, product_id, expected):
    case = Case("same", "x", None, None, product_id=3, is_new=is_new)
    assert verdict(case, Result(status, "why", product_id=product_id))[0] == expected
