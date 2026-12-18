# Ambiguities and decisions

A marketplace receives products from many sellers. The importer must decide, for each seller
entry, whether it is a product the catalog already has (link the seller to it) or a new one
(create it). The challenge statement leaves parts of that decision open on purpose, and the
supplied files contain cases that force a choice.

This page lists each open question, what the data shows, what I decided, and the option I
rejected. The counts come from `data/ProductEntry.json` (269 seller entries) and
`data/catalog.db` (975 products, no seller links).

Two assumptions guide every decision (the full list is in [assumptions.md](assumptions.md)):

- **A wrong link is worse than a duplicate.** A duplicate product can be merged later. A wrong
  link shows a seller under a product they do not sell, and is hard to notice.
- **The catalog belongs to the marketplace.** Sellers add links and new products. They do not
  edit products that already exist.

## Is it the same product?

### When do two different names mean the same product?

Sellers write the same product in slightly different ways. Three sellers offer the same tablet:

| Seller | Name in the file | Catalog product |
| --- | --- | --- |
| OutdoorGear | `Tablet iPad Pro 12.9"` | `Tablet iPad Pro 12.9"` |
| KitchenPlus | `Tablet iPad Pro 12.9''` | same |
| GadgetZone | `Tablet iPad Pro 12.9` | same |

- **Decision:** ignore accents, letter case, quote marks and extra spaces when comparing names.
  This alone matches 266 of the 269 entries.
- **Rejected:** comparing the raw text. 64 of those 266 entries would become duplicates.

### What about names in Portuguese?

Two entries are partly in Portuguese: "Roteador WiFi 6 TP-Link" (catalog: "Router WiFi 6
TP-Link") and "Processador AMD Ryzen 9 7950X" (catalog: "Processor AMD Ryzen 9 7950X").

- **Decision:** when no name matches exactly, a trained model scores the nearest products. It
  links both.
- **Rejected:** calling a translation service or an LLM during the import. It adds a network
  dependency for 2 of 269 entries.
- **Limit:** it works because the words look alike. A translation that looks nothing like the
  English name is usually missed and becomes a duplicate.

### Does a different brand or category mean a different product?

One entry says "Levi's" where the catalog says "Levis". Another says category "Photo" where the
catalog says "Photography". Also, 3 entries and 119 catalog products have no brand.

- **Decision:** compare brands without punctuation. A missing brand is unknown, not different. If
  both brands are present and differ, it is not an exact match. The exact step ignores category;
  the model uses it as one signal.
- **Rejected:** requiring brand and category to be equal. Both entries above would be duplicated.

### What if the importer is not sure?

The statement describes two results, duplicate or new. Some scores fall in between.

- **Decision:** a third result, `NEEDS_REVIEW`. The entry is printed in the report with its best
  candidate, and nothing is written. The supplied file produces none.
- **Rejected:** always linking to the best candidate, because of the first assumption above.

## What identifies a seller's entry?

### The file's Id does not fit the column

`SellerProduct.SellerProductId` is an `INTEGER` column, but every `Id` in the file is text, such
as `e7f8a9b0-c1d2-4e5f-4a5b-6c7d8e9f0a1b`. Three are not even valid UUIDs, for example
`uddd0000-eeee-4111-ffff-aaaa22223333`.

- **Decision:** change the column to `TEXT` and store the Id exactly as received. It is the
  seller's own key, so its format is not ours to judge.
- **Rejected:** generating our own integers, which loses the seller's key; or refusing the three
  malformed Ids, which drops valid products.

### The same Id appears more than once

| Case | Example | Decision |
| --- | --- | --- |
| Two sellers use the same Id (13 Ids) | GardenStore's "Curtain Rod Adjustable" and SportsHub's "Bookshelf 5-Shelf" | Unrelated. An Id only has meaning inside one seller, so both are linked |
| One seller repeats an Id for the same product (1 Id) | GardenStore sends "Câmera Canon EOS R6", then "Camera Canon EOS R6" | `ALREADY_LINKED`. No second row |
| One seller repeats an Id for a different product (not in the file) | | `NEEDS_REVIEW`. Nothing is written, because the two entries contradict each other |

- **Rejected:** making the Id unique across all sellers (it would refuse 13 valid entries), or
  letting the last entry win (it would silently move a link).

### One seller lists the same product twice

In 11 cases a seller sends one product under two different Ids. For example, OfficeSupply sends
"Basketball Spalding Official" twice, the second time with an extra space.

- **Decision:** one product, two link rows. The seller has two listings, and each Id is kept.
- **Rejected:** one row per seller and product. One of the seller's Ids would be lost.

## What may be written?

### Can a seller change an existing product?

When "Levi's" links to the product with brand "Levis", one of the two spellings could win.

- **Decision:** no. Existing `Product` rows are never modified.
- **Rejected:** taking the seller's values. One seller's spelling would change the product for
  everyone.

### Is the odd-looking brand an attack?

One entry, "Security Test Product", has the brand `TestBrand'; SELECT 1; --`. It looks like an
attempt to inject SQL.

- **Decision:** treat it as ordinary text. Every SQL statement uses parameters, so it cannot run.
  Nothing in the catalog matches it, so it is created, the only new product in the file.
- **Rejected:** removing or refusing it. That means guessing which text is suspicious, and real
  names contain quotes too.

### What happens if the same file is imported again?

The supplied `SellerProduct` table has no unique rule, so a second import could repeat every link.

- **Decision:** seller name plus seller Id must be unique in the database. A second run reports
  269 `ALREADY_LINKED` and changes nothing.
- **Rejected:** checking only in the code. Another program writing to the table could still create
  duplicates.

The resulting tables are described in [data-model.md](data-model.md), and the matching steps in
[matching.md](matching.md).
