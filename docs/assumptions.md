# Assumptions

What I took as true because the challenge does not say it. The options I compared, with examples
from the data, are in [ambiguities.md](ambiguities.md).

## New products

| Assumption | Why | Risk |
| --- | --- | --- |
| The importer creates new products | The file must be saved to the catalog, and only duplicates are not inserted | A real marketplace may want to approve them first |
| If nothing similar is found (best score below the limit), the product is new | A low score is not proof, but a duplicate can be merged later | Translated names become duplicates: with `laya`, 22 of 250 hard entries were missed |
| With `splink`, in doubt (0.173 to 0.5), nothing is created | Both a link and a new product could be wrong | The entry appears only in the report, so someone must read it |
| The seller's name, brand and category are good enough for a new product | They are the only source for it | Bad data gets in, such as "Security Test Product" |
| A product created now can match later entries in the file | Otherwise the file would add its own duplicates | The first seller's spelling becomes the catalog name |

The default matcher, `laya`, has one limit, 0.9043, and nothing goes to review for a doubtful score. `splink`
has two: it creates below 0.173 and links from 0.5.

## General

| Assumption | Why |
| --- | --- |
| A wrong link is worse than a duplicate | It shows a seller under a product they do not sell, and is hard to notice |
| Sellers never change existing products | The catalog belongs to the marketplace |
| The catalog is in English, and sellers may write in Portuguese | All but a few names are in English. A product created from a Portuguese entry keeps that name |
| The supplied catalog has no duplicates | No two products share a name; the importer does not merge existing ones |
| A seller is identified by name | The file has no seller id |
| One import runs at a time | Each file is one transaction: all of it is written, or none |
