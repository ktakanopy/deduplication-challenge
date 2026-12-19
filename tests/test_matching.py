import json
from pathlib import Path

import pytest

from catalog.consolidate import Catalog, SellerEntry, match
from catalog.db import Product
from catalog.matcher import (
    MatcherError,
    brands_conflict,
    cosine,
    decide,
    jaro_winkler,
    load_matcher,
    match_probability,
    normalize_brand,
    normalize_name,
    parse_matcher,
    trigrams,
)

ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts" / "matcher.json"


@pytest.fixture(scope="module")
def document():
    if not ARTIFACT.exists():
        pytest.skip("artifacts/matcher.json not built: render evaluation/training.qmd")
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def matcher(document):
    return parse_matcher(document)


def entry(name, brand=None, category=None):
    return SellerEntry(Id="x", SellerName="s", Name=name, Brand=brand, Category=category)


def product(name, brand=None, category=None, id=1):
    return Product(id, name, brand, category)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("  Garden   Hose ", "garden hose"),
        ("iPad Pro 12.9''", "ipad pro 12.9"),
        ('iPad Pro 12.9"', "ipad pro 12.9"),
        ("Câmera Ação", "camera acao"),
        (None, ""),
    ],
)
def test_normalize_name(text, expected):
    assert normalize_name(text) == expected


def test_brands():
    assert normalize_brand("Levi's") == normalize_brand("Levis")
    assert normalize_brand("TP-Link") == "tplink"
    assert not brands_conflict("Levi's", "Levis")
    assert not brands_conflict(None, "Levis")  # a missing brand is compatible
    assert brands_conflict("Levi's", "Wrangler")


def test_jaro_winkler_matches_known_values():
    # Reference values from jellyfish / DuckDB jaro_winkler_similarity.
    assert jaro_winkler("martha", "marhta") == pytest.approx(0.9611111111, abs=1e-9)
    assert jaro_winkler("dixon", "dicksonx") == pytest.approx(0.8133333333, abs=1e-9)
    assert jaro_winkler("ab", "ba") == 0.0
    assert jaro_winkler("same", "same") == 1.0


def test_nearest_ranks_closest_names_first_and_sees_added_products():
    catalog = Catalog([product("Garden Hose 50 Feet", id=1), product("Soccer Ball Size 5", id=2)])
    assert catalog.nearest("garden hose 50ft", 5)[0].id == 1
    assert catalog.nearest("", 5) == []
    catalog.add(product("Roteador WiFi 6", id=3))
    assert catalog.nearest("Roteador WiFi 6", 1)[0].id == 3


def test_nearest_gives_rare_trigrams_more_weight():
    # "Smart ... Pro" is in 19 names and "Lock" in one, so sharing "Lock" says more.
    plugs = [product(f"Smart Plug Pro {i}", id=i) for i in range(1, 20)]
    lock = product("Lock Keypad", id=50)
    query = trigrams("Smart Lock Pro")
    assert cosine(query, trigrams(plugs[0].name)) > cosine(query, trigrams(lock.name))
    assert Catalog([*plugs, lock]).nearest("Smart Lock Pro", 1)[0].id == 50


def test_nearest_breaks_ties_by_lower_id():
    catalog = Catalog([product("Garden Hose", id=7), product("Garden Hose", id=3)])
    assert [p.id for p in catalog.nearest("Garden Hose", 5)] == [3, 7]


def test_exact_step_without_a_matcher():
    catalog = Catalog([product("Jeans", "Levi's", id=1), product("Shirt", id=2)])
    assert match(entry("JEANS"), catalog, None).status == "LINKED"
    assert match(entry("Jeans", "Wrangler"), catalog, None).status == "CREATED"
    assert match(entry("Pants"), catalog, None).status == "CREATED"


@pytest.mark.parametrize(
    ("scores", "status"),
    [
        ([], "CREATED"),
        ([0.1, 0.0], "CREATED"),
        ([0.95, 0.2], "LINKED"),
        ([0.95, 0.9], "LINKED"),
        ([0.9], "LINKED"),
        ([0.5, 0.1], "CREATED"),
    ],
)
def test_decide(document, scores, status):
    policy = {"link_threshold": 0.9, "top_k": 5}
    matcher = parse_matcher({"model": document["model"], "policy": policy})
    assert decide([(s, i) for i, s in enumerate(scores)], matcher)[0] == status


def test_runtime_scorer_reproduces_the_saved_probabilities(matcher, document):
    references = document["reference_pairs"]
    assert len(references) >= 3
    for ref in references:
        e, c = ref["entry"], ref["candidate"]
        probability = match_probability(
            entry(e["name"], e["brand"], e["category"]),
            product(c["name"], c["brand"], c["category"]),
            matcher,
        )
        assert probability == pytest.approx(ref["probability"], abs=1e-9), ref["pair_id"]


def test_portuguese_cognate_scores_above_the_link_threshold(matcher):
    score = match_probability(
        entry("Roteador WiFi 6 TP-Link", "TP-Link", "Networking"),
        product("Router WiFi 6 TP-Link", "TP-Link", "Networking"),
        matcher,
    )
    assert score >= matcher.link_threshold


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (
            ("Multivitamin Men", "Centrum", "Supplements"),
            ("Multivitamin Women", "One A Day", "Supplements"),
        ),
        (
            ("Vacuum Cleaner Upright", "Shark", "Home Appliances"),
            ("Vacuum Cleaner Cordless", "Dyson", "Home Appliances"),
        ),
    ],
)
def test_close_siblings_score_below_the_link_threshold(matcher, left, right):
    assert match_probability(entry(*left), product(*right), matcher) < matcher.link_threshold


def test_exact_match_decides_alone_and_two_exact_matches_create_a_product(matcher):
    catalog = Catalog(
        [
            product("Hockey Skates Ice", "Bauer", "Sports", id=1),
            product("Hockey Stick Ice", "Bauer", "Sports", id=2),
        ]
    )
    result = match(entry("Hockey  Skates Ice", "Bauer", "Sports"), catalog, matcher)
    assert (result.status, result.product_id, result.score) == ("LINKED", 1, 1.0)

    twins = Catalog([product("Jeans 501", "Levi's", id=1), product("Jeans 501", "Wrangler", id=2)])
    # No brand: the name belongs to both, and guessing could be a wrong link.
    result = match(entry("Jeans 501"), twins, matcher)
    assert (result.status, result.product_id, result.candidates) == ("CREATED", None, [])


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("model", "type"), "random_forest"),
        (("model", "prior"), 1.5),
        (("model", "comparisons", "name"), None),
        (("model", "comparisons", "brand", "exact", "u"), 0),
        (("model", "comparisons", "brand", "exact", "m"), "high"),
        (("policy", "link_threshold"), 1.5),
        (("policy",), None),
    ],
)
def test_malformed_artifact_is_a_clear_error(document, path, value):
    broken = json.loads(json.dumps(document))
    target = broken
    for key in path[:-1]:
        target = target[key]
    if value is None:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    with pytest.raises(MatcherError):
        parse_matcher(broken)


def test_unreadable_artifact_is_a_clear_error(tmp_path):
    with pytest.raises(MatcherError, match="cannot read"):
        load_matcher(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(MatcherError, match="cannot read"):
        load_matcher(bad)


IPHONE = product("iPhone 15 Pro", "Apple", "Electronics")


def test_the_same_iphone_with_extra_spaces_links(matcher):
    entry_ = entry("iPhone  15 pro", "Apple", "Electronics")
    assert match(entry_, Catalog([IPHONE]), matcher).status == "LINKED"


@pytest.mark.xfail(
    strict=True, reason="known limit: Splink's strict limit turns extra words into a duplicate"
)
@pytest.mark.parametrize("name", ["Apple iPhone 15 Pro", "Celular iPhone 15 Pro"])
def test_the_same_iphone_with_extra_words_links(matcher, name):
    assert match(entry(name, "Apple", "Electronics"), Catalog([IPHONE]), matcher).status == "LINKED"


@pytest.mark.parametrize("name", ["iPhone 14 Pro", "iPhone 16 Pro"])
def test_an_iphone_with_another_number_does_not_link(matcher, name):
    assert match(entry(name, "Apple", "Electronics"), Catalog([IPHONE]), matcher).status != "LINKED"


@pytest.mark.xfail(strict=True, reason="known defect: Splink cannot tell which word changed")
@pytest.mark.parametrize("name", ["iPhone 15", "iPhone 15 Pro Max"])
def test_an_iphone_with_another_word_does_not_link(matcher, name):
    assert match(entry(name, "Apple", "Electronics"), Catalog([IPHONE]), matcher).status != "LINKED"
