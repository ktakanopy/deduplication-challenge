# The challenge: catalog consolidation

A summary, in my own words, of the take-home this repository answers.

## Context

An online store is becoming a marketplace: besides its own products, it will sell products from
other stores (sellers). Several sellers may offer the same product, and each one describes it in
its own way, so the details can differ slightly.

## What is provided

- A SQLite database with two tables: the store's products, and the links between products and
  sellers.
- A file with products from different sellers.

## What to build

A system that reads the file and saves its products to the catalog:

| The entry is | Product table | Seller link table |
| --- | --- | --- |
| A duplicate of a catalog product | Not inserted | Existing product linked to the seller |
| Not a duplicate | Inserted | Linked to the seller |

The second row is my reading: the challenge states the duplicate case explicitly and implies
this one.

## Ground rules

- Understanding the problem and the solution counts more than scale or production readiness.
- Some points are ambiguous on purpose. Mine are answered in
  [docs/assumptions.md](docs/assumptions.md) and [docs/ambiguities.md](docs/ambiguities.md).
- The database may be changed.
- Using AI is allowed and encouraged.
