# Delivery plan: catalog consolidation on the supplied data

Deadline: 19 December 2026, 23:59. Each part below is a brief for one Opus 5.5 subagent at medium
effort. Every agent reads this file first, then its own part.

## Why the rework

The repository was built before the data arrived. The supplied files differ from what it assumed.

| | Assumed by the current code | Supplied |
| --- | --- | --- |
| Tables | `products(id, title)`, `product_sellers(product_id, seller_id)` | `Product(Id, Name, Brand, Category)`, `SellerProduct(Id, SellerName, ProductId, SellerProductId INTEGER NOT NULL)` |
| Input | JSON Lines with `title`, `seller_id` | JSON array with `Id`, `SellerName`, `Name`, `Brand`, `Category` |
| Text | Long web titles with model codes and capacities (WDC-PAVE) | Short generic names such as "Garden Hose 50 Feet" |
| Labels | WDC pair labels | None. `SellerProduct` is empty |

Measured on the supplied data: 975 catalog products, 269 seller entries from 20 sellers. 202 entries
match a catalog name exactly, 64 more after whitespace, quote and accent cleanup, 2 are Portuguese
cognates of catalog names, and 1 is new (a SQL-injection probe in `Brand`).

## Parts and order

| Part | Brief | Depends on | Owns |
| --- | --- | --- | --- |
| 1 | [Ingestion on the real schema](01-ingestion.md) | step 0 | `src/catalog/`, `tests/`, `demo/` |
| 2 | [Labelled pairs with an LLM judge](02-labelled-pairs.md) | step 0 | `evaluation/pairs/`, `evaluation/data/` |
| 3 | [Fit, evaluate, wire the matcher](03-matcher-notebook.md) | 1 and 2 | `evaluation/` (rest), `src/catalog/matching/learned.py`, `artifacts/matcher.json` |
| 4 | [Legacy archive and documentation](04-cleanup-docs.md) | 3 | `training/`, `research/`, `README.md`, `docs/`, repo root |

Parts 1 and 2 run in parallel. An agent edits only the paths it owns. If it needs a change
elsewhere, it stops and reports instead of editing.

**Step 0, done by the orchestrator before launch:** `git mv catalog.db data/catalog.db` and
`git mv ProductEntry.json data/ProductEntry.json`. These two files are the pristine inputs and are
never written to. Everything runs against a copy.

## Decisions every part follows

1. **Runtime has no Laya and no WDC.** Brand, model and capacity extraction has nothing to extract
   from these names, and the capacity rule would skip "iPhone 15 Pro", an exact catalog match.
2. **Matching is a ladder.** Normalized-name equality first, then a learned pair scorer over the
   top 5 retrieved candidates. The learned scorer is fitted in part 3.
3. **Three outcomes for an entry that is not an exact match:** link (score at or above the link
   threshold and clear of the runner-up), create (best score below the new-product threshold), or
   needs review (in between). A review entry writes nothing to `Product` or `SellerProduct`.
4. **A false merge costs more than a duplicate.** A duplicate product can be merged later. A wrong
   link hides a product from its seller. Thresholds are chosen for precision first.
5. **The seller's `Id` is an opaque string**, scoped to the seller. It is stored as given,
   including the three malformed UUIDs.
6. **Database changes**, applied by an idempotent migration:
   - `SellerProduct.SellerProductId` becomes `TEXT`. The table is empty, so it is rebuilt.
   - Unique index on `(SellerName, SellerProductId)`. Index on `ProductId`.
   - New table `ConsolidationDecision` recording every entry's outcome, score and reason per run.
   - `Product` rows that already exist are never modified.
7. **Repeated entries:**
   - Same seller and same `Id` again, resolving to the same product: no new row, reported as
     already linked.
   - Same seller and same `Id`, resolving to a different product: no write, reported as a conflict.
   - Same `Id` from two different sellers: unrelated, both linked.
   - Same seller, same product, different `Id`: two link rows. The seller has two listings.
8. **A new product** is inserted with whitespace-collapsed `Name` and the seller's `Brand` and
   `Category` as given. All SQL is parameterized.
9. **Portuguese** is handled by fuzzy similarity on cognates. Non-cognates are a stated limitation.
10. **No LLM at runtime.** The importer and the notebook rerun without an API key.

## Shared contracts

- `catalog.matching.normalization.normalize_name(text: str | None) -> str`: Unicode NFKD with
  accents removed, casefolded, quote and inch marks dropped, whitespace collapsed.
- Entry fields in Python: `seller_name`, `seller_product_id`, `name`, `brand`, `category`.
- Scorer protocol: `score(entry, candidates) -> list[CandidateScore]`, score is a match
  probability in `[0, 1]`.
- Statuses: `LINKED`, `ALREADY_LINKED`, `CREATED`, `NEEDS_REVIEW`, `CONFLICT`, `INVALID`.
- Pair labels: `evaluation/data/pairs.jsonl`, schema in part 2.
- Fitted matcher: `artifacts/matcher.json`, schema in part 3.

## Decisions taken at launch

The user launched the work without answering in the review, so the recommended options apply.

- **Judge labels:** the part 2 subagent judges the pairs itself. No API key is used. The prompt
  file and the model id are committed with the labels.
- **Laya and WDC work:** moved to `research/wdc-laya/` with a one-page note on why it was rejected.
- **Shipped scorer:** whichever of Splink and logistic regression wins on the validation split.
  Part 3 reports why.
