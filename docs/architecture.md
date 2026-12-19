# Architecture

How the code is organized, how one file goes through it, and the decisions behind that shape.

## Overview

![cli.py and app/ call consolidate.py, which uses retrieval.py, matcher.py and db.py. Those read the LaBSE or TFIDF model, the artifacts and models folders, and catalog.db. The evaluation folder trains the models offline](images/architecture.svg)

The importer runs as one process against one SQLite file. Training is separate: it runs by hand, and the
importer only reads what it produces.

| Part | What it does |
| --- | --- |
| [`cli.py`](../src/catalog/cli.py) | Reads the command's options, starts the import and prints the report |
| [`consolidate.py`](../src/catalog/consolidate.py) | Runs the steps: validate, exact name, retriever, matcher, decide, write |
| [`retrieval.py`](../src/catalog/retrieval.py) | Finds the 5 nearest products. The `labse` model is downloaded; the `tfidf` one is built from the catalog names at each import |
| [`matcher.py`](../src/catalog/matcher.py) | Cleans names, scores each candidate with `splink` or `laya`, and applies the limits |
| [`db.py`](../src/catalog/db.py) | Holds the importer's SQL. Every value from a seller is sent as a parameter |
| [`app/`](../app/main.py) | The browser app. It runs the same steps on a temporary copy of the catalog |

## Data flow

![Flow from the JSON file through the six steps to the five statuses and the tables each one writes](images/flow.svg)

- Before the first entry, `db.py` makes `SellerProductId` a text column and adds two indexes. Existing
  `Product` rows are never modified.
- `NEEDS_REVIEW` and `INVALID` exist only in the report. There is no review table yet
  ([next steps](next-steps.md)).
- A created product joins the catalog in memory at once, so a later entry of the same file can link to it.
- With `--json`, the report also has the reason, the score and the candidates of each entry.

## Decisions

### The models can be swapped

![consolidate.py depends on two contracts, Retriever and Matcher. TF-IDF and LaBSE follow the first, Splink and Laya the second](images/strategies.svg)

`consolidate.py` does not know which model it is using. A third way to search or to score is one new class
and one line in `RETRIEVERS` or `MATCHERS`.

- **Each matcher brings its own limits.** Splink links from 0.5 and Laya from 0.9043, because their scores
  are on different scales.
- **The large libraries load only when chosen.** `tfidf` with `splink` needs only `pydantic` and `typer`.
- **With `--matcher none`, only exact names link.** Every other valid entry creates a product.

What each model does is in [models.md](models.md).

### All of a file is saved, or none of it

![When all entries are processed the rows are committed. When an error happens midway, all rows are rolled back](images/transaction.svg)

A file imported halfway would be hard to repair. With one transaction, an error leaves the catalog's rows
as they were, and the file can simply be imported again.

### Smaller decisions

| Decision | Why | Cost |
| --- | --- | --- |
| The whole catalog is loaded into memory | 975 products fit easily, and the code stays short | The first thing to change for a large catalog |
| The trained Splink model is a JSON file | The importer needs no Splink installed. It gives the same scores: largest difference 1.11e-16 over 1,493 pairs | The scoring code exists twice, so a test compares it with reference pairs |
| A wrong `--db` path is an error | SQLite would otherwise create an empty catalog | None |

## Tests

`uv run pytest -q` takes a few seconds. No test loads LaBSE or Laya: small fakes take their place.

| File in [`tests/`](../tests/) | What it checks |
| --- | --- |
| `test_db.py` | The migration |
| `test_matching.py` | Cleaning names, scoring and deciding |
| `test_strategies.py` | Swapping retrievers and matchers |
| `test_ingest.py` | The whole import, including the supplied file |
| `test_workspace.py`, `test_app.py` | The browser app. Skipped without the `app` extra |
| `test_portuguese.py`, `test_balanced.py` | The experiments. Skipped without the `evaluation` extra |

Four tests are marked as known failures: other iPhones that Splink links to "iPhone 15 Pro".
