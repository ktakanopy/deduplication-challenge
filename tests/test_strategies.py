"""The two strategies: how candidates are found (retriever) and how they are scored (matcher).

The importer only calls their methods, so these tests plug in small fakes. No model is loaded.
"""

import json
from pathlib import Path

import pytest
from conftest import entry
from typer.testing import CliRunner

from catalog import cli
from catalog.cli import app
from catalog.consolidate import Catalog, SellerEntry, consolidate_file, match
from catalog.db import Product
from catalog.matcher import (
    LayaMatcher,
    MatcherError,
    SplinkMatcher,
    load_laya,
    make_matcher,
    match_probability,
    pair_text,
    read_policy,
)
from catalog.retrieval import RetrieverError, TfidfRetriever, make_retriever

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()
SPLINK = ROOT / "artifacts" / "matcher.json"


def seller(name, brand=None, category=None):
    return SellerEntry(Id="x", SellerName="s", Name=name, Brand=brand, Category=category)


class LastProduct:
    """A retriever that always answers with the products it was given, newest first."""

    def __init__(self):
        self.products = []

    def add(self, products):
        self.products.extend(products)

    def nearest(self, name, k):
        return [(product, 1.0) for product in reversed(self.products)][:k]


class FixedMatcher:
    """A matcher that gives each candidate the next score of its list, and records what it saw."""

    def __init__(self, scores, link=0.9, new=0.3, top_k=5):
        self.scores, self.link_threshold, self.new_threshold, self.top_k = scores, link, new, top_k
        self.seen = []

    def score(self, entry, products):
        self.seen.append([p.id for p in products])
        return self.scores[: len(products)]


# --- Retrievers -------------------------------------------------------------------------------


def test_catalog_asks_its_retriever_for_the_nearest_products():
    retriever = LastProduct()
    catalog = Catalog(
        [Product(1, "Garden Hose", None, None), Product(2, "Ball", None, None)], retriever
    )
    assert [p.id for p in catalog.nearest("anything", 5)] == [2, 1]
    catalog.add(Product(3, "Lamp", None, None))  # a product created later reaches the retriever
    assert [p.id for p in catalog.nearest("anything", 1)] == [3]


def test_catalog_uses_tfidf_unless_told_otherwise():
    assert isinstance(Catalog([]).retriever, TfidfRetriever)


def test_make_retriever_knows_its_names():
    assert isinstance(make_retriever("tfidf"), TfidfRetriever)
    with pytest.raises(RetrieverError, match="tfidf, labse"):
        make_retriever("bm25")


# --- Matchers ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scores", "status", "product_id"),
    [
        ([0.95, 0.1], "LINKED", 2),  # the retriever put product 2 first; the matcher liked it
        ([0.5, 0.1], "NEEDS_REVIEW", 2),
        ([0.1, 0.05], "CREATED", None),
    ],
)
def test_match_scores_what_the_retriever_found_and_decides_with_the_matcher_thresholds(
    scores, status, product_id
):
    catalog = Catalog([Product(1, "A", None, None), Product(2, "B", None, None)], LastProduct())
    matcher = FixedMatcher(scores)
    result = match(seller("Something else"), catalog, matcher)
    assert (result.status, result.product_id) == (status, product_id)
    assert matcher.seen == [[2, 1]]  # the candidates, in the retriever's order


def test_result_keeps_the_candidates_with_both_scores():
    catalog = Catalog([Product(1, "A", None, None), Product(2, "B", None, None)], LastProduct())
    result = match(seller("Something else"), catalog, FixedMatcher([0.95, 0.1]))
    assert [(c.product.id, c.similarity, c.score) for c in result.candidates] == [
        (2, 1.0, 0.95),
        (1, 1.0, 0.1),
    ]
    assert result.product_id == 2


def test_consolidate_file_takes_both_strategies(make_catalog, write_entries):
    catalog = make_catalog([("Garden Hose", None), ("Soccer Ball", None)])
    path = write_entries([entry("Something else")])
    report = consolidate_file(catalog, path, FixedMatcher([0.99]), LastProduct())
    assert [(r.status, r.product_id) for r in report.results] == [("LINKED", 2)]


def test_splink_matcher_scores_like_match_probability():
    artifact = ROOT / "artifacts" / "matcher.json"
    if not artifact.exists():
        pytest.skip("artifacts/matcher.json not built")
    matcher = make_matcher("splink", artifact)
    assert isinstance(matcher, SplinkMatcher)
    products = [
        Product(1, "Garden Hose 50 Feet", None, None),
        Product(2, "Soccer Ball", None, None),
    ]
    expected = [match_probability(seller("Garden Hose 50ft"), p, matcher) for p in products]
    assert matcher.score(seller("Garden Hose 50ft"), products) == expected


class FakeLaya:
    """Answers like the Laya library: one {"answers": {"same": {"noul": p}}} per text."""

    def __init__(self):
        self.texts = []

    def predict_batch(self, texts, question, **options):
        self.texts.extend(texts)
        return [{"answers": {"same": {"noul": 0.1 * (i + 1)}}} for i, _ in enumerate(texts)]


def test_laya_matcher_asks_about_each_pair_and_keeps_the_order():
    agent = FakeLaya()
    matcher = LayaMatcher(agent, link_threshold=0.9, new_threshold=0.9, top_k=5)
    products = [
        Product(1, "Router WiFi 6", "TP-Link", "Networking"),
        Product(2, "Ball", None, None),
    ]
    scores = matcher.score(seller("Roteador WiFi 6", "TP-Link", "Networking"), products)
    assert scores == pytest.approx([0.1, 0.2])
    assert agent.texts[0] == pair_text("Roteador WiFi 6", "TP-Link", "Networking", products[0])
    assert agent.texts[1].endswith("Catalog product: Ball | brand: unknown | category: unknown")
    assert matcher.score(seller("x"), []) == []  # nothing to ask


def test_laya_artifact_has_a_valid_policy():
    document = json.loads((ROOT / "artifacts" / "laya.json").read_text(encoding="utf-8"))
    link, new, top_k = read_policy(document["policy"])
    # One limit, chosen by evaluation/training.qmd: link at or above it, create below it.
    assert 0 < link == new < 1 and top_k == 5


def test_laya_without_its_model_is_a_clear_error(tmp_path):
    artifact = tmp_path / "laya.json"
    artifact.write_text(
        json.dumps(
            {
                "model": str(tmp_path / "missing"),
                "policy": {"link_threshold": 0.9, "new_threshold": 0.9, "top_k": 5},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(MatcherError, match="does not exist"):
        load_laya(artifact)


def test_make_matcher_knows_its_names():
    with pytest.raises(MatcherError, match="splink, laya"):
        make_matcher("bm25")


# --- The command line -------------------------------------------------------------------------


def run(make_catalog, write_entries, *extra):
    catalog = make_catalog([("Garden Hose", None)])
    path = write_entries([entry("Garden Hose")])
    return runner.invoke(app, ["ingest", "--db", str(catalog), "--input", str(path), *extra])


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--matcher", "bm25"], "unknown matcher"),
        (
            ["--matcher", "splink", "--matcher-file", str(SPLINK), "--retriever", "bm25"],
            "unknown retriever",
        ),
    ],
)
def test_cli_rejects_an_unknown_strategy(make_catalog, write_entries, args, message):
    result = run(make_catalog, write_entries, *args)
    assert result.exit_code == 1
    assert message in result.stderr


def test_cli_retriever_without_matcher_is_an_error(make_catalog, write_entries):
    result = run(make_catalog, write_entries, "--matcher", "none", "--retriever", "labse")
    assert result.exit_code == 2
    assert "need a matcher" in result.output


def test_cli_uses_labse_and_laya_by_default(make_catalog, write_entries, monkeypatch):
    chosen = []
    monkeypatch.setattr(cli, "retriever_setup_problem", lambda name: None)
    monkeypatch.setattr(cli, "matcher_setup_problem", lambda name, path: None)
    monkeypatch.setattr(cli, "make_matcher", lambda name, path: chosen.append(name))
    monkeypatch.setattr(cli, "make_retriever", lambda name: chosen.append(name))
    assert run(make_catalog, write_entries).exit_code == 0
    assert chosen == ["laya", "labse"]


def test_cli_laya_without_a_file_is_an_error(make_catalog, write_entries, tmp_path):
    result = run(
        make_catalog, write_entries, "--matcher", "laya", "--matcher-file", str(tmp_path / "x.json")
    )
    assert result.exit_code == 1
    assert "cannot read" in result.stderr
    assert "--retriever tfidf --matcher splink" in result.stderr  # the way out


def test_setup_problem_names_what_laya_is_missing(tmp_path):
    from catalog.matcher import setup_problem

    assert setup_problem("splink") is None
    artifact = tmp_path / "laya.json"
    artifact.write_text(json.dumps({"model": str(tmp_path / "absent")}))
    problem = setup_problem("laya", artifact)
    if problem and "language extra" in problem:
        pytest.skip("the language extra is not installed")
    assert "not trained yet" in problem
    (tmp_path / "absent").mkdir()
    assert setup_problem("laya", artifact) is None


def test_setup_problem_names_what_labse_is_missing(monkeypatch):
    from catalog import retrieval

    assert retrieval.setup_problem("tfidf") is None
    monkeypatch.setattr(retrieval, "find_spec", lambda name: None)
    assert "language extra" in retrieval.setup_problem("labse")
    pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(retrieval, "find_spec", lambda name: object())
    monkeypatch.setattr(retrieval, "LABSE", ("nobody/no-such-model", "0" * 40))
    assert "not downloaded" in retrieval.setup_problem("labse")


def test_cli_stops_before_loading_labse_when_it_is_not_downloaded(
    make_catalog, write_entries, monkeypatch
):
    loaded = []
    monkeypatch.setattr(cli, "retriever_setup_problem", lambda name: "LaBSE is not downloaded yet")
    monkeypatch.setattr(cli, "matcher_setup_problem", lambda name, path: None)
    monkeypatch.setattr(cli, "make_matcher", lambda name, path: loaded.append(name))
    monkeypatch.setattr(cli, "make_retriever", lambda name: loaded.append(name))
    result = run(make_catalog, write_entries, "--retriever", "labse", "--matcher", "splink")
    assert result.exit_code == 1
    assert "LaBSE is not downloaded yet" in result.stderr
    assert "--retriever tfidf --matcher splink" in result.stderr
    assert loaded == []  # nothing loaded, so nothing downloaded


def test_cli_gives_the_setup_hint_only_for_labse_and_laya(make_catalog, write_entries, tmp_path):
    missing = str(tmp_path / "x.json")
    result = run(
        make_catalog,
        write_entries,
        "--retriever",
        "tfidf",
        "--matcher",
        "splink",
        "--matcher-file",
        missing,
    )
    assert result.exit_code == 1
    assert "cannot read" in result.stderr
    assert cli.SETUP_HINT not in result.stderr
