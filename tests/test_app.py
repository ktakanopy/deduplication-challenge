"""The browser app, driven by Streamlit's own test runner. tfidf and splink only: no model."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "main.py"


@pytest.fixture
def app():
    test = AppTest.from_file(str(APP), default_timeout=60)
    test.session_state["retriever"] = "tfidf"  # the defaults, labse and laya, load large models
    test.session_state["matcher"] = "splink"
    return test.run()


def button(app, text):
    return next(b for b in app.button if text in b.label)


def fill(app, name, brand="Apple", category="Electronics"):
    app.text_input(key="name").set_value(name)
    app.text_input(key="brand").set_value(brand)
    app.text_input(key="category").set_value(category)


def test_the_app_starts_with_the_catalog_and_no_error(app):
    assert not app.exception
    assert app.session_state.workspace.counts() == {"Product": 975, "SellerProduct": 0}
    assert {"Products", "Seller links"} <= {m.label for m in app.metric}


def test_analysing_shows_the_candidates_and_writes_nothing(app):
    fill(app, "iPhone 14 Pro")
    button(app, "Analyse").click().run()
    assert not app.exception
    table = app.dataframe[0].value
    assert len(table) == 5
    assert {"Similarity", "Score", "Product"} <= set(table.columns)
    # At most one candidate is marked as the chosen product. Which one, if any, depends on the
    # fitted Splink weights, which training may change.
    assert table["Product"].str.startswith("🏆").sum() <= 1
    assert app.session_state.workspace.counts()["SellerProduct"] == 0


def test_inserting_says_what_was_written_and_the_catalog_tab_shows_it(app):
    fill(app, "Security Test Product", brand="", category="Misc")
    button(app, "Insert").click().run()
    assert not app.exception
    assert app.session_state.workspace.counts() == {"Product": 976, "SellerProduct": 1}
    texts = [m.value for m in app.markdown]
    assert any("New **Product** #976" in t for t in texts)
    assert any("New **SellerProduct**" in t for t in texts)
    assert any("Last insertion" in i.value for i in app.info)
    assert app.text_input(key="seller_id").value == "demo-2"  # ready for the next one


def test_analysing_without_some_columns_compares_the_two_decisions(app):
    fill(app, "Roteador WiFi 6 TP-Link", brand="TP-Link", category="Networking")
    app.multiselect(key="ignore").set_value(["brand", "category"])
    button(app, "Analyse").click().run()
    assert not app.exception
    texts = [m.value for m in app.markdown]
    assert "**Without brand and category**" in texts
    assert any("LINKED to #21" in t and "CREATED as a new product" in t for t in texts)
    assert any("decision changes" in w.value for w in app.warning)
    assert app.session_state.workspace.counts() == {"Product": 975, "SellerProduct": 0}


def test_without_ignored_columns_there_is_no_comparison(app):
    fill(app, "iPhone 14 Pro")
    button(app, "Analyse").click().run()
    assert not any(m.value.startswith("**Without") for m in app.markdown)


def test_inserting_keeps_the_ignored_columns(app):
    fill(app, "Security Test Product", brand="Acme", category="Misc")
    app.multiselect(key="ignore").set_value(["brand", "category"])
    button(app, "Insert").click().run()
    assert not app.exception
    product = app.session_state.workspace.products()[976]
    assert (product.brand, product.category) == ("Acme", "Misc")


def test_ignoring_columns_needs_splink(app, monkeypatch):
    from catalog import matcher

    assert not app.multiselect(key="ignore").disabled
    monkeypatch.setattr(matcher, "setup_problem", {"laya": "Laya missing"}.get)  # do not load it
    app.selectbox(key="matcher").set_value("laya").run()
    assert app.multiselect(key="ignore").disabled


def test_random_hard_case_fills_the_form(app):
    button(app, "Random").click().run()
    assert app.text_input(key="name").value
    assert app.session_state.case is not None


def test_reset_gives_back_the_original_catalog(app):
    fill(app, "Security Test Product", brand="", category="Misc")
    button(app, "Insert").click().run()
    button(app, "Reset").click().run()
    assert app.session_state.workspace.counts() == {"Product": 975, "SellerProduct": 0}
    assert not app.exception


def test_without_the_models_the_app_starts_with_the_light_option(monkeypatch):
    from catalog import matcher, retrieval

    missing = {"labse": "LaBSE missing", "laya": "Laya missing"}
    monkeypatch.setattr(retrieval, "setup_problem", missing.get)
    monkeypatch.setattr(matcher, "setup_problem", missing.get)
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert (app.session_state.retriever, app.session_state.matcher) == ("tfidf", "splink")
    assert any("not set up yet" in w.value and "Laya missing" in w.value for w in app.warning)
    assert not button(app, "Analyse").disabled

    app.selectbox(key="retriever").set_value("labse").run()
    assert any("LaBSE missing" in e.value for e in app.error)
    assert button(app, "Analyse").disabled
