# Part 1: ingestion on the real schema

Read [the overview](00-overview.md) first. Its decisions and contracts are fixed.

## Goal

`catalog ingest` reads `data/ProductEntry.json` and consolidates it into a copy of
`data/catalog.db`, using deterministic matching only. Part 3 adds the learned scorer through the
protocol this part defines.

## Paths

- **Owns:** `src/catalog/` (except `matching/laya.py` and `matching/splink.py`), `tests/`, `demo/`,
  `pyproject.toml`.
- **Leave alone:** `training/`, `evaluation/`, `research/`, `README.md`, `docs/`, `artifacts/`.
- `matching/laya.py` and `matching/splink.py` stay on disk untouched but nothing imports them after
  this part. Part 4 archives them.

## Current state

The runtime is about 1,300 lines built for a different schema. Read `service.py`, `repository.py`,
`models.py`, `reader.py`, `cli.py` and `matching/` before changing anything. Keep the shape
(reader, repository, service, policy, CLI) and replace the contents. Expect the result to be
smaller than what is there.

## Work

1. **Models** (`models.py`). `SellerEntry` with the five contract fields, validated with pydantic:
   `name` and `seller_name` non-blank, `seller_product_id` any non-empty string, `brand` and
   `category` optional. `CatalogProduct(id, name, brand, category)`. The statuses from the overview.
2. **Reader** (`reader.py`). Parse a JSON array of objects with `Id`, `SellerName`, `Name`,
   `Brand`, `Category`. A malformed element yields an `INVALID` result with its index and does not
   stop the run. A file that is not a JSON array is a startup error.
3. **Repository** (`repository.py`). Standard-library `sqlite3`, no SQLAlchemy. Foreign keys on.
   - `migrate()`: idempotent, in one transaction, exactly the changes in overview decision 6.
     Refuse to rebuild `SellerProduct` if it has rows whose `SellerProductId` would be lost.
   - `ConsolidationDecision(Id, RunId, EntryIndex, SellerName, SellerProductId, RawName, Status,
     ProductId, Score, Reason, CreatedAt)`.
   - `link`, `create_and_link`, `record_decision`. A product insert and its link commit together.
   - Drop the `fcntl` lock and the schema-reflection checks. Replace them with one check that the
     two expected tables and their columns exist.
4. **Normalization** (`matching/normalization.py`). Replace the file with `normalize_name` and
   `normalize_brand`. `normalize_brand` also removes punctuation so `Levi's` equals `Levis` and
   `Black+Decker` equals `BLACK+DECKER`. Remove the capacity, iPhone, dimension and pack rules.
5. **Retrieval** (`matching/retrieval.py`). Replace the FTS5 side database with an in-memory
   character-trigram index over normalized names, cosine-ranked, pure Python. `add(product)` makes
   a product created during the run retrievable by the next entry. No second SQLite file.
6. **Scorer protocol and policy** (`matching/base.py`, `matching/policy.py`).
   - `ExactScorer`: 1.0 when normalized names are equal and brands do not conflict (a missing
     brand on either side is not a conflict), otherwise 0.0.
   - `Policy(link_threshold, new_threshold, margin)` implementing overview decision 3.
   - With `ExactScorer`, an entry with no exact match is created. That is expected in this part.
7. **Service** (`service.py`). For each entry: retrieve, score, decide, apply overview decision 7,
   write, record the decision, add a created product to the index.
8. **CLI** (`cli.py`). `catalog ingest --db PATH --input PATH [--matcher PATH]`. It migrates, runs,
   prints one JSON line per entry and a summary of counts by status. Without `--matcher` it uses
   `ExactScorer`. It refuses to write to `data/catalog.db` itself.
9. **Remove** `demo.py`, `demo/`, the `seed-demo` command, the `laya` extra and `sqlalchemy`.

## Tests

Replace the contents of `tests/` with tests for this runtime. Delete `test_entity_scale.py`,
`test_entity_verification.py`, `test_laya_training.py`, `test_wdc.py`, `test_evaluation.py`,
`test_scorers.py` and `test_recovery.py`: they test code that leaves the runtime.

Cover each case with a small in-test database, not the full files:

- Double spaces, `12.9''` against `12.9"`, `Câmera` against `Camera` link to the existing product.
- `Levi's` against `Levis` links. A different brand on the same name does not.
- `'; SELECT 1; --` in `Brand` is stored verbatim and the tables are intact.
- Each of the four repeated-entry cases in overview decision 7.
- A second run over the same file changes no rows in `Product` or `SellerProduct`.
- `migrate()` twice is a no-op. The migrated column accepts a UUID string.
- A created product is found by a later entry in the same run.
- One end-to-end test on copies of the real files asserting: `Product` grows by exactly 3
  (the probe and the two Portuguese cognates, which part 3 will turn into links), and every other
  entry is `LINKED` or `ALREADY_LINKED`.

## Done when

- `uv run pytest -q` passes and `uv run ruff check` is clean.
- This runs and prints a summary:
  `cp data/catalog.db /tmp/c.db && uv run catalog ingest --db /tmp/c.db --input data/ProductEntry.json`
- The report back lists: final line counts per file, the summary counts, and any place the real
  data contradicted this brief.
