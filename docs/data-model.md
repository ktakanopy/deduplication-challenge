# Data model

The catalog has two tables. `Product` holds what the store sells. `SellerProduct` records which seller
offers which product. The importer keeps both, and changes only `SellerProduct`.

![One Product has many SellerProduct rows. In SellerProduct, SellerProductId is now TEXT, the pair SellerName and SellerProductId is unique, and ProductId has an index](images/data-model.svg)

For example, three sellers offer the same iPad. After the import it is one row in `Product` (Id 14,
`Tablet iPad Pro 12.9"`) and three in `SellerProduct`:

| SellerName | ProductId | SellerProductId |
| --- | --- | --- |
| OutdoorGear | 14 | `a3b4c5d6-e7f8-4a5b-0c1d-2e3f4a5b6c7d` |
| KitchenPlus | 14 | `c3c3c3c3-d4d4-4e5e-f6f6-a7a7a7a7a7a7` |
| GadgetZone | 14 | `addd0000-eeee-4111-ffff-aaaa22223333` |

`SellerProductId` is the `Id` the seller sent: the seller's own code for the listing.

- **The Id must be text in the JSON.** A number, such as `123`, makes the entry `INVALID`: the supplied file has
  only text Ids, and guessing how to write a number (`123`, `00123`, `1.0`) could join two different Ids.
- **Seller names and Ids are kept as sent, spaces included.** `"MegaStore "` and `"MegaStore"` are two sellers.
  The supplied file has no such case; trimming them is a [next step](next-steps.md).

## What changed, and why

| Change | Problem it solves |
| --- | --- |
| `SellerProductId` is `TEXT`, not `INTEGER` | The Id must be kept exactly as sent. An `INTEGER` column in SQLite accepts a UUID, but rewrites text that looks like a number: `00123` becomes `123`, so two different Ids could become one. The supplied file has only UUID-like Ids; this protects later files |
| `SellerName` + `SellerProductId` is unique | Importing a file twice cannot duplicate a link, even if another program writes to the table. The Id alone is not unique: 13 Ids in the file are used by more than one seller |
| `ProductId` has an index | Finding the sellers of a product does not need to read the whole table |

## How the change is applied

The supplied `data/catalog.db` is never edited. Each import first checks the copy given in `--db` and
makes the changes that are missing. This is the function `migrate`, in
[`db.py`](../src/catalog/db.py):

1. **Column type.** SQLite cannot change the type of a column, so `SellerProduct` is dropped and created
   again. No data is lost, because the supplied table is empty. If an `INTEGER` table already has rows,
   the import stops with an error instead.
2. **Unique rule and index.** Each is created if it does not exist.

Both steps run inside the import's own transaction, after the write lock is taken. So they are saved
together with the import, or not at all, and a second import running at the same time can never rebuild the
table after the first one has written to it ([why](architecture.md#two-imports-at-the-same-time)). On a catalog
that is already up to date, nothing changes.

## What an import writes

| Result | `Product` | `SellerProduct` |
| --- | --- | --- |
| `LINKED` | No change | New row |
| `CREATED` | New row | New row |
| `ALREADY_LINKED` | No change | No change |
| `NEEDS_REVIEW`, `INVALID` | No change | No change |

- **Existing products are never edited.** A seller's spelling does not replace the catalog's.
- **A new product** takes the seller's name, without extra spaces, and the brand and category as sent.
- **A link must point to a real product.** The importer turns on SQLite's foreign key check.
- **Reviews, scores and reasons are not saved.** They appear only in the report
  ([next steps](next-steps.md)).

## When an Id or a product repeats

| The entry has | Result | In the supplied file |
| --- | --- | --- |
| Same seller, same Id, same product | `ALREADY_LINKED`: still one row | Once, GardenStore's Canon camera |
| Same seller, same Id, but another product or a new one | `NEEDS_REVIEW`: nothing is written, because the entries contradict each other | Never |
| Another seller, same Id | Unrelated: one row for each seller | 13 Ids |
| Same seller, same product, another Id | Two listings: two rows | 11 cases |

The reasons for these choices are in [ambiguities.md](ambiguities.md#what-identifies-a-sellers-entry).
The tests are in [`test_db.py`](../tests/test_db.py) and [`test_ingest.py`](../tests/test_ingest.py).
