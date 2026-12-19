# Assumptions

What I took as true because the challenge does not say it. The options I compared, with examples
from the data, are in [ambiguities.md](ambiguities.md).

## New products

| Assumption | Why | Risk |
| --- | --- | --- |
| The importer creates new products | The file must be saved to the catalog, and only duplicates are not inserted | A real marketplace may want to approve them first |
| If nothing similar is found (best score below the limit), the product is new | A low score is not proof, but a duplicate can be merged later | Translated names become duplicates: with `laya`, 101 of 578 test entries became duplicates |
| The seller's name, brand and category are good enough for a new product | They are the only source for it | Bad data gets in, such as "Security Test Product" |
| A product created now can match later entries in the file | Otherwise the file would add its own duplicates | The first seller's spelling becomes the catalog name |

Each matcher has one limit: `laya` links from 0.9423 and `splink` from 0.9156, and below it a product is created.
No score sends an entry to review; sending doubtful scores to a person is a [next step](next-steps.md).

## General

| Assumption | Why |
| --- | --- |
| A wrong link is worse than a duplicate | It shows a seller under a product they do not sell, and is hard to notice |
| Sellers never change existing products | The catalog belongs to the marketplace |
| The catalog is in English, and sellers may write in Portuguese | All but a few names are in English. A product created from a Portuguese entry keeps that name |
| The supplied catalog has no duplicates | No two products share a name; the importer does not merge existing ones |
| A seller is identified by name | The file has no seller id |
| One import runs at a time | Each file is one transaction: all of it is written, or none |
