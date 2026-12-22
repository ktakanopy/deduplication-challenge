"""`catalog predict`: the decision with and without some columns. TF-IDF and Splink, no model."""

import json

import pytest
from conftest import DATA, entry
from typer.testing import CliRunner

from catalog.cli import app

runner = CliRunner()
ROUTER = {
    "Id": "1",
    "SellerName": "S",
    "Name": "Roteador WiFi 6 TP-Link",
    "Brand": "TP-Link",
    "Category": "Networking",
}


@pytest.fixture(autouse=True)
def at_the_root(monkeypatch):
    monkeypatch.chdir(DATA.parent)  # the fitted weights are found from there


def run(db, path, *extra):
    return runner.invoke(app, ["predict", "--db", str(db), "--input", str(path), *extra])


def predictions(db, path, *extra):
    result = run(db, path, "--json", *extra)
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)["entries"]


def test_ignoring_both_columns_changes_the_decision_and_writes_nothing(write_entries):
    catalog = DATA / "catalog.db"
    before = catalog.read_bytes()
    both = ("--ignore", "brand", "--ignore", "category")
    [found] = predictions(catalog, write_entries([ROUTER]), *both)
    assert (found["all_columns"]["status"], found["all_columns"]["product_id"]) == ("LINKED", 21)
    assert (found["ignoring"]["status"], found["ignoring"]["product_id"]) == ("CREATED", None)
    assert found["ignoring"]["score"] < found["all_columns"]["score"]

    text = run(catalog, write_entries([ROUTER]), *both).stdout
    assert "Changed decisions: 1" in text
    assert "'Roteador WiFi 6 TP-Link': LINKED 21" in text
    assert catalog.read_bytes() == before


def test_ignoring_the_brand_removes_the_conflict_of_the_exact_step(make_catalog, write_entries):
    catalog = make_catalog([("Garden Hose", "Acme")])
    path = write_entries([entry("Garden Hose", brand="Other")])
    [found] = predictions(catalog, path, "--ignore", "brand")
    assert found["all_columns"]["status"] == "CREATED"
    assert (found["ignoring"]["status"], found["ignoring"]["product_id"]) == ("LINKED", 1)


def test_ignoring_is_optional(make_catalog, write_entries):
    catalog = make_catalog([("Garden Hose", "Acme")])
    path = write_entries([entry("Garden Hose")])
    [found] = predictions(catalog, path)
    assert (found["all_columns"]["status"], found["ignoring"]) == ("LINKED", None)
    text = run(catalog, path).stdout
    assert "ignoring" not in text and "Changed" not in text


def test_the_name_cannot_be_ignored(make_catalog, write_entries):
    result = run(make_catalog([]), write_entries([]), "--ignore", "name")
    assert result.exit_code == 2


def test_an_invalid_entry_does_not_stop_the_others(make_catalog, write_entries):
    catalog = make_catalog([("Garden Hose", None)])
    path = write_entries([entry(" "), entry("Garden Hose")])
    found = predictions(catalog, path, "--ignore", "category")
    assert [e["ignoring"]["status"] for e in found] == ["INVALID", "LINKED"]
