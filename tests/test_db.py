import sqlite3
from contextlib import closing

import pytest
from conftest import rows

from catalog import db

UUID = "a1b2c3d4-e5f6-4a5b-8c9d-0e1f2a3b4c5d"


def schema(path):
    return rows(path, "SELECT type, name, sql FROM sqlite_schema ORDER BY name")


def migrated(path):
    connection = db.connect(path)
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        db.migrate(connection)
    return connection


def test_migrate_twice_is_a_no_op(make_catalog):
    path = make_catalog([("Garden Hose", None)])
    migrated(path).close()
    once = schema(path)
    migrated(path).close()
    assert schema(path) == once
    names = {name for _, name, _ in once}
    assert {"UX_SellerProduct_Seller_SellerProductId", "IX_SellerProduct_ProductId"} <= names


def test_migrated_column_accepts_a_uuid_and_enforces_uniqueness(make_catalog):
    path = make_catalog([("Garden Hose", None)])
    with closing(migrated(path)) as connection:
        with connection:
            db.link(connection, "S", UUID, 1)
        with pytest.raises(sqlite3.IntegrityError), connection:
            db.link(connection, "S", UUID, 1)
    assert rows(path, "SELECT SellerProductId, typeof(SellerProductId) FROM SellerProduct") == [
        (UUID, "text")
    ]


def test_foreign_key_is_enforced(make_catalog):
    path = make_catalog([("Garden Hose", None)])
    with closing(migrated(path)) as connection:
        with pytest.raises(sqlite3.IntegrityError), connection:
            db.link(connection, "S", "x", 999)


def test_refuses_to_rebuild_a_seller_table_with_rows(make_catalog):
    path = make_catalog([("Garden Hose", None)])
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "INSERT INTO SellerProduct (SellerName, ProductId, SellerProductId) VALUES ('S', 1, 7)"
        )
    with pytest.raises(sqlite3.DatabaseError, match="has rows"):
        migrated(path)
    assert rows(path, "SELECT SellerProductId FROM SellerProduct") == [(7,)]


def test_missing_tables_are_a_clear_error(tmp_path):
    path = tmp_path / "empty.db"
    sqlite3.connect(path).close()
    with pytest.raises(sqlite3.DatabaseError, match="Product and SellerProduct"):
        db.connect(path)


def test_migrate_refuses_to_run_outside_a_transaction(make_catalog):
    with closing(db.connect(make_catalog([("Garden Hose", None)]))) as connection:
        with pytest.raises(sqlite3.ProgrammingError):
            db.migrate(connection)
