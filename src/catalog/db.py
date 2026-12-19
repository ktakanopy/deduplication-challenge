"""The SQL. Every statement is parameterized; existing Product rows are never modified."""

import sqlite3
from dataclasses import dataclass
from pathlib import Path

SELLER_PRODUCT = """
CREATE TABLE SellerProduct (
    Id INTEGER PRIMARY KEY AUTOINCREMENT,
    SellerName TEXT NOT NULL,
    ProductId INTEGER CONSTRAINT FK_Product_Id REFERENCES Product (Id) NOT NULL,
    SellerProductId TEXT NOT NULL
);"""

INDEXES = """
CREATE UNIQUE INDEX IF NOT EXISTS UX_SellerProduct_Seller_SellerProductId
    ON SellerProduct (SellerName, SellerProductId);
CREATE INDEX IF NOT EXISTS IX_SellerProduct_ProductId ON SellerProduct (ProductId);"""


@dataclass(frozen=True)
class Product:
    id: int
    name: str
    brand: str | None
    category: str | None


# How long an import waits for another import on the same file to finish. One import with LaBSE and
# Laya takes about 10 seconds, so the default of 5 seconds would make the second one fail.
LOCK_TIMEOUT_SECONDS = 60


def connect(path: Path) -> sqlite3.Connection:
    # mode=rw: a wrong path is an error instead of a new, empty catalog.
    connection = sqlite3.connect(
        f"{path.resolve().as_uri()}?mode=rw", uri=True, timeout=LOCK_TIMEOUT_SECONDS
    )
    connection.execute("PRAGMA foreign_keys = ON")
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_schema")}
    if not {"Product", "SellerProduct"} <= tables:
        connection.close()
        raise sqlite3.DatabaseError(f"{path} has no Product and SellerProduct tables")
    return connection


def migrate(connection: sqlite3.Connection) -> None:
    """Idempotent. The seller's Id is an opaque string (some are UUIDs), so the column becomes
    TEXT; the table is rebuilt because SQLite cannot change a column type. Then the indexes.

    It runs inside the caller's transaction, after the write lock is taken, so the check and the
    change see the same table: another import cannot write between them.
    """
    if not connection.in_transaction:
        raise sqlite3.ProgrammingError("migrate must run inside the import's transaction")
    column_types = {
        row[1]: row[2] for row in connection.execute("PRAGMA table_info(SellerProduct)")
    }
    statements = []
    if column_types["SellerProductId"].upper() != "TEXT":
        if count(connection, "SellerProduct"):
            raise sqlite3.DatabaseError("SellerProduct has rows: refusing to rebuild it")
        statements = ["DROP TABLE SellerProduct", SELLER_PRODUCT]
    # executescript would commit on its own and end the transaction, so one statement at a time.
    for statement in statements + INDEXES.split(";"):
        if statement.strip():
            connection.execute(statement)


def count(connection: sqlite3.Connection, table: str) -> int:
    # Table names cannot be parameters; callers pass one of the two literal names.
    return connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def products(connection: sqlite3.Connection) -> list[Product]:
    rows = connection.execute("SELECT Id, Name, Brand, Category FROM Product ORDER BY Id")
    return [Product(*row) for row in rows]


def linked_product(connection: sqlite3.Connection, seller: str, seller_id: str) -> int | None:
    row = connection.execute(
        "SELECT ProductId FROM SellerProduct WHERE SellerName = ? AND SellerProductId = ?",
        (seller, seller_id),
    ).fetchone()
    return row[0] if row else None


def link(connection: sqlite3.Connection, seller: str, seller_id: str, product_id: int) -> None:
    connection.execute(
        "INSERT INTO SellerProduct (SellerName, ProductId, SellerProductId) VALUES (?, ?, ?)",
        (seller, product_id, seller_id),
    )


def create_product(
    connection: sqlite3.Connection, name: str, brand: str | None, category: str | None
) -> Product:
    cursor = connection.execute(
        "INSERT INTO Product (Name, Brand, Category) VALUES (?, ?, ?)", (name, brand, category)
    )
    return Product(cursor.lastrowid, name, brand, category)
