# Data model

The catalog keeps the two supplied tables. `Product` is one sellable item. `SellerProduct` says
that a seller offers a product, under the seller's own `Id`. The importer adds no table.

## Tables after the migration

```text
Product                                   SellerProduct
  Id        INTEGER PK AUTOINCREMENT  ◄──    ProductId        INTEGER NOT NULL  (FK, indexed)
  Name      TEXT NOT NULL                    Id               INTEGER PK AUTOINCREMENT
  Brand     TEXT                             SellerName       TEXT NOT NULL
  Category  TEXT                             SellerProductId  TEXT NOT NULL     (was INTEGER)

  UNIQUE (SellerName, SellerProductId)
```

`Product` is not changed by the migration, and existing `Product` rows are never updated. A
seller's spelling of the brand or category does not overwrite the catalog's.

## Migration

`db.migrate` runs at the start of every import and is idempotent (`test_migrate_twice_is_a_no_op`).

1. If `SellerProductId` is not `TEXT`: drop and recreate `SellerProduct` with the `TEXT`
   column. SQLite cannot alter a column type. The supplied table is empty, and the migration
   refuses to rebuild a table that has rows.
2. Create `UX_SellerProduct_Seller_SellerProductId` (unique) and `IX_SellerProduct_ProductId`
   if they do not exist.

Both steps run in one transaction. `PRAGMA foreign_keys = ON` is set on every connection, so a
link to a product that does not exist fails.

| Change | Why |
| --- | --- |
| `SellerProductId` to `TEXT` | Every seller `Id` in the file is a UUID string, 3 of them malformed. It is the seller's key, stored as given. |
| Unique `(SellerName, SellerProductId)` | The same Id from two sellers is unrelated (13 Ids in the file); from one seller it is one listing. Makes a rerun unable to duplicate links. |
| Index on `ProductId` | "Which sellers offer this product" is the main query on the table. |

## Repeated entries

| Case | In the supplied file | Result |
| --- | --- | --- |
| Same seller, same Id, same product | GardenStore `e5e5e5e5-…`, "Câmera Canon EOS R6" then "Camera Canon EOS R6" | First `LINKED`, second `ALREADY_LINKED`; one row |
| Same seller, same Id, different product | Not in the file | `NEEDS_REVIEW`, nothing written |
| Same seller, same Id, would create a product | Not in the file | `NEEDS_REVIEW`, nothing written |
| Same Id, different sellers | 13 Ids | Both `LINKED`; two rows |
| Same seller, same product, different Ids | 11 (seller, product) pairs | Both `LINKED`; two rows, one per listing |
| The whole file again | Second run | 269 `ALREADY_LINKED`, no write |

The two cases not in the file are covered by `test_repeated_entries` in `tests/test_ingest.py`.

## New products

A `CREATED` entry inserts `Product(Name, Brand, Category)` with the seller's name whitespace
collapsed and the brand and category as given, then the link. The new product is added to the
in-memory catalog at once, so a later entry in the same file links to it instead of creating it
again (`test_created_product_is_found_by_a_later_entry`). All SQL is parameterized, so the
probe brand `TestBrand'; SELECT 1; --` is stored as text.

## What is not stored

Review and invalid entries are reported in the output only. Scores and reasons are not
persisted. A production version would keep a decision log and a review queue (see the README).
