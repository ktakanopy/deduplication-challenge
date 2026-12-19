import json
import shutil

import pytest
from conftest import DATA, entry, rows
from typer.testing import CliRunner

from catalog import consolidate, db
from catalog.cli import app

runner = CliRunner()
MATCHER = DATA.parent / "artifacts" / "matcher.json"
SPLINK = ("--retriever", "tfidf", "--matcher", "splink", "--matcher-file", str(MATCHER))
EXACT = ("--matcher", "none")  # exact names only


def ingest(db_path, input_path, *extra):
    args = ["ingest", "--db", str(db_path), "--input", str(input_path), "--json", *(extra or EXACT)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def statuses(report):
    return [(e["status"], e["product_id"]) for e in report["entries"]]


@pytest.mark.parametrize(
    ("catalog_name", "seller_name"),
    [
        ("Garden Hose 50 Feet", "Garden  Hose   50 Feet"),
        ('iPad Pro 12.9"', "iPad Pro 12.9''"),
        ("Camera Canon EOS R6", "Câmera Canon EOS R6"),
    ],
)
def test_spelling_variants_link_to_the_existing_product(
    make_catalog, write_entries, catalog_name, seller_name
):
    catalog = make_catalog([("Unrelated Thing", None), (catalog_name, "Brand")])
    report = ingest(catalog, write_entries([entry(seller_name, brand="Brand")]))
    assert statuses(report) == [("LINKED", 2)]
    assert rows(catalog, "SELECT COUNT(*) FROM Product") == [(2,)]


def test_brand_punctuation_links_but_a_different_brand_creates(make_catalog, write_entries):
    catalog = make_catalog([("Jeans 501 Original", "Levi's")])
    entries = [
        entry("Jeans 501 Original", id="a", brand="Levis"),
        entry("Jeans 501 Original", id="b", brand="Wrangler"),
    ]
    assert statuses(ingest(catalog, write_entries(entries))) == [("LINKED", 1), ("CREATED", 2)]


def test_a_name_shared_by_two_products_does_not_pick_one(make_catalog, write_entries):
    # Without a brand, the name matches both. With exact names only, no product is chosen.
    catalog = make_catalog([("Jeans 501 Original", "Levi's"), ("Jeans 501 Original", "Wrangler")])
    report = ingest(catalog, write_entries([entry("Jeans 501 Original", brand=None)]))
    assert statuses(report) == [("CREATED", 3)]
    assert "several products" in report["entries"][0]["reason"]


def test_sql_in_brand_is_stored_verbatim(make_catalog, write_entries):
    catalog = make_catalog([("Garden Hose", None)])
    probe = "TestBrand'; SELECT 1; --"
    report = ingest(catalog, write_entries([entry("Security Test Product", brand=probe)]))
    assert statuses(report) == [("CREATED", 2)]
    assert rows(catalog, "SELECT Brand FROM Product WHERE Id = 2") == [(probe,)]
    assert rows(catalog, "SELECT COUNT(*) FROM SellerProduct") == [(1,)]


def test_repeated_entries(make_catalog, write_entries):
    catalog = make_catalog([("Garden Hose", None), ("Soccer Ball", None)])
    entries = [
        entry("Garden Hose", seller="A", id="x"),
        # Same seller, same Id, same product: nothing new.
        entry("Garden  hose", seller="A", id="x"),
        # Same seller, same Id, another product: not imported, the stored link stays.
        entry("Soccer Ball", seller="A", id="x"),
        # Same seller, same Id, would create a product: not imported either.
        entry("Brand New Thing", seller="A", id="x"),
        # Same Id from another seller: unrelated.
        entry("Soccer Ball", seller="B", id="x"),
        # Same seller, same product, another Id: a second listing.
        entry("Garden Hose", seller="A", id="y"),
    ]
    report = ingest(catalog, write_entries(entries))
    assert [e["status"] for e in report["entries"]] == [
        "LINKED",
        "ALREADY_LINKED",
        "INVALID",
        "INVALID",
        "LINKED",
        "LINKED",
    ]
    assert "linked to 1" in report["entries"][2]["reason"]
    assert rows(catalog, "SELECT COUNT(*) FROM Product") == [(2,)]
    assert rows(
        catalog, "SELECT SellerName, SellerProductId, ProductId FROM SellerProduct ORDER BY Id"
    ) == [("A", "x", 1), ("B", "x", 2), ("A", "y", 1)]


def test_created_product_is_found_by_a_later_entry(make_catalog, write_entries):
    catalog = make_catalog([("Garden Hose", None)])
    entries = [
        entry("Roteador WiFi 6", seller="A", id="1"),
        entry("Roteador  WiFi 6", seller="B", id="2"),
    ]
    assert statuses(ingest(catalog, write_entries(entries))) == [("CREATED", 2), ("LINKED", 2)]


def test_invalid_element_does_not_stop_the_run(make_catalog, write_entries):
    catalog = make_catalog([("Garden Hose", None)])
    report = ingest(catalog, write_entries([entry("   "), "not an object", entry("Garden Hose")]))
    assert [e["status"] for e in report["entries"]] == ["INVALID", "INVALID", "LINKED"]
    assert report["counts"]["INVALID"] == 2


def test_input_that_is_not_an_array_is_an_error(make_catalog, write_entries):
    catalog = make_catalog([("Garden Hose", None)])
    path = write_entries({"Name": "x"})
    result = runner.invoke(app, ["ingest", "--db", str(catalog), "--input", str(path), *EXACT])
    assert result.exit_code == 1
    assert "JSON array" in result.stderr


def test_failure_midway_leaves_the_database_unchanged(make_catalog, write_entries, monkeypatch):
    catalog = make_catalog([("Garden Hose", None)])
    entries = [entry("Garden Hose", id="1"), entry("Brand New Thing", id="2")]

    def broken_create(*args):
        raise RuntimeError("disk full")

    monkeypatch.setattr(db, "create_product", broken_create)
    with pytest.raises(RuntimeError):
        consolidate.consolidate_file(catalog, write_entries(entries))
    assert rows(catalog, "SELECT COUNT(*) FROM SellerProduct") == [(0,)]
    assert rows(catalog, "SELECT COUNT(*) FROM Product") == [(1,)]


def test_human_readable_report(make_catalog, write_entries):
    catalog = make_catalog([("Garden Hose", None)])
    path = write_entries([entry("Garden Hose", id="1"), entry("Brand New Thing", id="2")])
    result = runner.invoke(app, ["ingest", "--db", str(catalog), "--input", str(path), *EXACT])
    assert result.exit_code == 0, result.output
    assert "LINKED         1" in result.stdout
    assert "Product: 1 -> 2" in result.stdout
    assert "'Brand New Thing'" in result.stdout


def test_supplied_files_end_to_end(tmp_path):
    catalog = tmp_path / "catalog.db"
    shutil.copyfile(DATA / "catalog.db", catalog)
    entries = DATA / "ProductEntry.json"

    first = ingest(catalog, entries)
    created = [e["name"] for e in first["entries"] if e["status"] == "CREATED"]
    assert sorted(created) == [
        "Processador AMD Ryzen 9 7950X",
        "Roteador WiFi 6 TP-Link",
        "Security Test Product",
    ]
    assert first["counts"] == {
        "LINKED": 265, "ALREADY_LINKED": 1, "CREATED": 3, "INVALID": 0,
    }  # fmt: skip
    assert first["after"] == {"Product": 978, "SellerProduct": 268}

    second = ingest(catalog, entries)
    assert second["counts"]["ALREADY_LINKED"] == 269
    assert second["after"] == first["after"]


@pytest.mark.skipif(not MATCHER.exists(), reason="artifacts/matcher.json not built")
def test_supplied_files_end_to_end_with_the_matcher(tmp_path):
    catalog = tmp_path / "catalog.db"
    shutil.copyfile(DATA / "catalog.db", catalog)
    entries = DATA / "ProductEntry.json"

    first = ingest(catalog, entries, *SPLINK)
    # The two Portuguese cognates now link; only the genuinely new product is created.
    by_name = {e["name"]: e for e in first["entries"]}
    assert [e["name"] for e in first["entries"] if e["status"] == "CREATED"] == [
        "Security Test Product"
    ]
    assert by_name["Roteador WiFi 6 TP-Link"]["status"] == "LINKED"
    assert by_name["Processador AMD Ryzen 9 7950X"]["status"] == "LINKED"
    assert first["counts"]["LINKED"] == 267
    assert first["after"] == {"Product": 976, "SellerProduct": 268}

    second = ingest(catalog, entries, *SPLINK)
    assert second["counts"]["ALREADY_LINKED"] == 269
    assert second["after"] == first["after"]


def test_malformed_matcher_is_an_error(make_catalog, write_entries, tmp_path):
    catalog = make_catalog([("Garden Hose", None)])
    bad = tmp_path / "matcher.json"
    bad.write_text(json.dumps({"model": {"type": "nope"}, "policy": {}}), encoding="utf-8")
    path = write_entries([entry("Garden Hose")])
    args = ["ingest", "--db", str(catalog), "--input", str(path)]
    args += ["--retriever", "tfidf", "--matcher", "splink", "--matcher-file", str(bad)]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "model.type" in result.stderr
    assert rows(catalog, "SELECT COUNT(*) FROM SellerProduct") == [(0,)]


def test_two_imports_at_once_do_not_create_the_same_product_twice(make_catalog, write_entries):
    """The second import must read the catalog only after the first one has saved its rows."""
    import threading
    import time

    from catalog.retrieval import TfidfRetriever

    class SlowStart(TfidfRetriever):  # stands for loading LaBSE and Laya, which takes seconds
        def add(self, products):
            super().add(products)
            time.sleep(0.5)

    catalog = make_catalog([("Mouse Logitech MX Master", "Logitech")])
    consolidate.consolidate_file(catalog, write_entries([]))  # migrate, as a first import would
    new = {"name": "Harmonica Hohner Special 20", "brand": "Hohner"}
    files = {
        seller: write_entries([entry(seller=seller, id=f"{seller}-1", **new)], f"{seller}.json")
        for seller in ("StoreA", "StoreB")
    }
    statuses = {}

    def run(seller):
        report = consolidate.consolidate_file(catalog, files[seller], None, SlowStart())
        statuses[seller] = report.results[0].status

    first = threading.Thread(target=run, args=("StoreA",))
    second = threading.Thread(target=run, args=("StoreB",))
    first.start()
    time.sleep(0.1)
    second.start()
    first.join()
    second.join()

    assert statuses == {"StoreA": "CREATED", "StoreB": "LINKED"}
    assert rows(catalog, "SELECT COUNT(*) FROM Product WHERE Name LIKE 'Harmonica%'") == [(1,)]


def test_two_first_imports_keep_both_sellers_links(make_catalog, write_entries, monkeypatch):
    """On a catalog never migrated, the second import must not rebuild the table after the first
    one has written to it. Import A starts while import B is checking whether to migrate."""
    import threading
    import time

    catalog = make_catalog([("Mouse Logitech MX Master", "Logitech")])  # not migrated
    files = {
        seller: write_entries(
            [entry("Mouse Logitech MX Master", seller=seller, id=f"{seller}-1")], f"{seller}.json"
        )
        for seller in ("StoreA", "StoreB")
    }
    first = threading.Thread(target=consolidate.consolidate_file, args=(catalog, files["StoreA"]))
    real_count = db.count

    def count_and_let_a_run(connection, table):
        result = real_count(connection, table)
        if table == "SellerProduct" and first.ident is None:
            first.start()  # A runs now, after B has counted and before B changes the table
            time.sleep(0.3)
        return result

    monkeypatch.setattr(db, "count", count_and_let_a_run)
    consolidate.consolidate_file(catalog, files["StoreB"])
    first.join()

    assert sorted(rows(catalog, "SELECT SellerName FROM SellerProduct")) == [
        ("StoreA",),
        ("StoreB",),
    ]
