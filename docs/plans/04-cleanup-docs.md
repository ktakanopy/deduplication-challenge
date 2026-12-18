# Part 4: legacy archive and documentation

Read [the overview](00-overview.md) first. Parts 1 to 3 are finished when this starts. Take every
number from `artifacts/matcher.json`, the executed notebook and a fresh importer run. Do not copy
numbers from these plans.

## Goal

A public repository an evaluator can understand in ten minutes and run in two, and that the
author can defend line by line in a 90-minute interview. The guideline grades technical decisions
and their justification, stated assumptions, and awareness of limitations and future evolution.

## Paths

- **Owns:** `README.md`, `docs/`, `GLOSSARY.md`, `training/`, `research/`, `artifacts/` (legacy
  JSON only, not `matcher.json`), `.gitignore`, repository root files.
- **Leave alone:** `src/`, `tests/`, `evaluation/`, `data/`, `artifacts/matcher.json`. If the
  documentation and the code disagree, report it instead of changing the code.

## Work

1. **Legacy.** Follow the reviewer's answer in the overview. Under the recommended option:
   `git mv` `training/`, `src/catalog/matching/laya.py`, `src/catalog/matching/splink.py`, the
   legacy `artifacts/*.json` and `docs/entity-extraction.md` into `research/wdc-laya/`. Write
   `research/wdc-laya/README.md`, one page: what was tried, what it scored on WDC, and the three
   concrete reasons it was not used on the supplied data (nothing to extract from short names,
   the capacity rule rejects an exact match, WDC titles do not resemble this catalog). Nothing in
   `src/` or `tests/` may import from `research/`.
2. **Root cleanup.** Remove `read.me`, the empty `AGENTS.md`, `nvim.log`, `dedup.png` (10 MB),
   `dedup.excalidraw`, the two `catalog-consolidation-*.excalidraw` files and
   `docs/sdd/plan-catalog-consolidation.md`. Confirm `*.pdf` stays ignored: the challenge documents are
   confidential and must not be committed. Simplify the artifacts rules in `.gitignore`.
3. **README.md**, in this order, about 150 lines:
   - What it does, in three sentences, with the result on the supplied file.
   - Run it: install, copy the database, ingest, inspect with two `sqlite3` queries, run tests.
   - How a decision is made: a small diagram of normalize, retrieve, score, decide.
   - Ambiguities found and how each was resolved. A table: the ambiguity, the evidence in the
     data, the decision, the alternative rejected. Cover: the integer column against UUID ids,
     malformed ids, repeated ids within and across sellers, one seller listing a product twice,
     brand and category variants, Portuguese names, missing brands, the injection probe, the
     missing unique constraint, what to do when unsure, whether a seller entry may update a
     catalog product.
   - Database changes and why.
   - Evaluation: how labels were made, the headline numbers with intervals, a link to the
     notebook.
   - Limitations and next steps: non-cognate translation, catalog enrichment from seller data,
     a review queue UI, an LLM judge for the review band, scale beyond in-memory retrieval,
     concurrent importers.
   - How AI was used: what was delegated, what was verified by hand, including the label audit.
4. **docs/.** Rewrite to match the code that exists. Keep it to three pages: `architecture.md`
   (modules and data flow), `matching.md` (features, model, thresholds), `data-model.md` (tables,
   migration, repeated-entry rules). Delete `ingestion-walkthrough.md`,
   `recovery-and-testing.md`, `evaluation.md` and `matching-policy.md` once their still-true
   content has moved. Delete `docs/plans/` last, after the user confirms.
   **`docs/training.md` is required by the user and is the most important page.** It documents
   the data science work end to end, written so the author can present it. Sections:
   - *Data analysis.* What the catalog and the seller file contain: sizes, missing brands and
     categories, the kinds of variation seen between an entry and its catalog product (with
     counts and one real example each), the planted ambiguities, and the hard negatives inside
     the catalog. What that analysis ruled out (WDC-PAVE, entity extraction) and why.
   - *Data preparation.* Why there were no labels. The three pair sources and how each was
     built, candidate generation, the LLM judge (prompt, model id, blind to scores), labels by
     construction, the synthetic rewrites and their known weakness, the product-level split, the
     dropped cross-split rows, the human audit and its agreement rate. Counts by source, label
     and split.
   - *Splink training.* The comparison levels for each field and why, how `m` and `u` were
     estimated, the prior, the fitted match weights as a table with a reading of the largest
     ones, and the exact commands to refit.
   - *Model comparison and threshold.* The baselines and logistic regression next to Splink on
     validation, which model ships and why, how the thresholds were chosen, the cost argument.
   - *Results.* Real test split, synthetic stress set, recall by slice, entry-level results on
     the supplied file, intervals, error analysis.
   - *Limitations.* Small easy test set, judge-only labels where not audited, synthetic noise,
     non-cognate translations.
   Every number is taken from the executed notebook or `artifacts/matcher.json` and each section
   links to the notebook section and the code that produced it. `matching.md` then covers only
   the runtime side and links here.
5. **GLOSSARY.md.** Update terms to the ones the code uses now.
6. **Fresh-clone check.** Clone the repository into a temporary directory, follow the README
   exactly, and confirm every command works and every number in the README matches the output.

## Done when

- The fresh-clone check passes.
- `git ls-files` shows no PDF, no file over 1 MB other than the notebook, and no legacy path
  outside `research/`.
- `uv run pytest -q` and `uv run ruff check` pass.
- The report back lists what was moved and deleted, any README claim that could not be verified
  against output, and anything in the code that looks hard to defend in the interview.
