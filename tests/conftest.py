import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "data"

# The schema of the supplied data/catalog.db, before migration.
ORIGINAL_SCHEMA = """
CREATE TABLE Product (Id INTEGER PRIMARY KEY AUTOINCREMENT, Name TEXT NOT NULL, Brand TEXT,
    Category TEXT);
CREATE TABLE SellerProduct (Id INTEGER PRIMARY KEY AUTOINCREMENT, SellerName TEXT NOT NULL,
    ProductId INTEGER CONSTRAINT FK_Product_Id REFERENCES Product (Id) NOT NULL,
    SellerProductId INTEGER NOT NULL);
"""


def entry(name, seller="S1", id="id-1", brand=None, category="Cat"):
    return {"Id": id, "SellerName": seller, "Name": name, "Brand": brand, "Category": category}


def rows(db: Path, query: str) -> list[tuple]:
    with closing(sqlite3.connect(db)) as connection:
        return connection.execute(query).fetchall()


@pytest.fixture
def make_catalog(tmp_path):
    def make(products: list[tuple[str, str | None]]) -> Path:
        db = tmp_path / "catalog.db"
        with closing(sqlite3.connect(db)) as connection, connection:
            connection.executescript(ORIGINAL_SCHEMA)
            connection.executemany(
                "INSERT INTO Product (Name, Brand, Category) VALUES (?, ?, 'Cat')", products
            )
        return db

    return make


@pytest.fixture
def write_entries(tmp_path):
    def write(entries: list[dict], name: str = "entries.json") -> Path:
        path = tmp_path / name
        path.write_text(json.dumps(entries), encoding="utf-8")
        return path

    return write
