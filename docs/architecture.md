# Architecture

The importer is four Python modules and one JSON file of fitted numbers. It runs as one process
against one SQLite file. Fitting the model is a separate, offline step in `evaluation/`; the
importer does not import anything from there.

## Modules

| Module | Lines | What it owns |
| --- | ---: | --- |
| [`cli.py`](../src/catalog/cli.py) | 70 | `catalog ingest --db --input [--matcher] [--json]`: loads the matcher, calls `consolidate_file`, prints the report. |
| [`consolidate.py`](../src/catalog/consolidate.py) | 239 | The algorithm top to bottom: read and validate entries, the in-memory `Catalog`, `match` (steps 1 to 3), `consolidate` (step 4, the write), one transaction per file. |
| [`matcher.py`](../src/catalog/matcher.py) | 230 | Text normalization, trigrams and cosine, Jaro-Winkler, comparison levels, the Fellegi-Sunter score, `decide`. No database, no I/O except reading `matcher.json`. |
| [`db.py`](../src/catalog/db.py) | 85 | The SQL: connect, migrate, read products, look up a link, insert a link, insert a product. Every statement is parameterized. |

## Data flow

```text
ProductEntry.json ──► read_entries ──► SellerEntry or an error message per element
catalog.db ──► connect (mode=rw) ──► migrate ──► Catalog(products)   (by normalized name + trigrams)

for each entry, inside one transaction:
    match(entry)        exact step ─► nearest 5 ─► match_probability ─► decide
    consolidate(entry)  already linked? ─► create product? ─► insert link
                        a created product is added to Catalog, so a later entry can link to it

Report(results, table sizes before and after) ──► text or --json
```

## Decisions that shape the code

- **Load the whole catalog into memory.** 975 products fit easily, and the nearest-neighbour
  search is a full scan that computes TF-IDF weights from the current catalog each time. This is the first thing to change for a large
  catalog (see the README's next steps).
- **One transaction per file.** Either every entry is written or nothing is. An exception in
  the middle of a file rolls back all of it (`test_failure_midway_leaves_the_database_unchanged`).
  An invalid element is not an exception: it is reported as `INVALID` and the run continues.
- **The model is data, not code.** `matcher.json` holds the prior, `m` and `u` for every
  comparison level, and the thresholds. `match_probability` in `matcher.py` turns them into a
  score with a sum and a sigmoid, so the importer does not need Splink, DuckDB or numpy. The notebook checks
  that this reproduces Splink's own probabilities (largest difference 1.11e-16 over 1,493
  pairs), and `tests/test_matching.py` checks it against reference pairs stored in the artifact.
- **Without `--matcher` the importer still works.** Only the exact step runs, and anything that
  is not an exact match creates a product. This is the precision-first fallback.
- **`mode=rw` on connect.** A mistyped `--db` path fails instead of creating an empty catalog.

## Output

Each entry gets one `Result`: `status`, `reason`, `product_id` (the linked or created product,
or the best candidate for review), `score`, and the entry's name and seller keys.

| Status | Meaning | Writes |
| --- | --- | --- |
| `LINKED` | Matched an existing product | One `SellerProduct` row |
| `ALREADY_LINKED` | This seller already linked this `Id` to the same product | Nothing |
| `CREATED` | No product matches | One `Product` row and one `SellerProduct` row |
| `NEEDS_REVIEW` | Unsure, or contradicts an existing link | Nothing |
| `INVALID` | Missing or blank required field | Nothing |

Review and invalid entries exist only in the output. There is no review table: a review queue
is a next step, not part of this assessment.

## Tests

`uv run pytest -q` runs 48 tests in under a second: the migration (`test_db.py`), matching
and scoring (`test_matching.py`), and the importer end to end, including both supplied-file runs
(`test_ingest.py`).
