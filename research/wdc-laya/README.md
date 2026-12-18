# Archived: entity extraction with Laya and Splink on WDC

This folder keeps the approach the repository started with, before the assessment data arrived.
It is not used by the importer, the tests or the notebook, and nothing outside this folder
imports from it. The code here imports modules that no longer exist (`catalog.models`,
`catalog.matching.normalization`, …) and will not run as is; it is kept as a record.

## What was tried

Seller offers were expected to be long web titles, such as "Samsung 870 EVO 1 TB SSD
MZ-77E1T0B/AM". The plan:

1. Extract brand, model number and capacity from each title. Rules proposed values; a fine-tuned
   Laya model checked each value in context (`catalog_matching/laya.py`, `training/entities/`).
2. Retrieve candidates with SQLite FTS5 and score pairs with Splink on the extracted fields
   (`catalog_matching/splink.py`, `training/fit_splink.py`).
3. Link only above a precision gate chosen on validation, with an iPhone capacity rule as a
   variant check.

WDC-PAVE (Web Data Commons product attribute values) provided labelled extraction data; WDC
product pairs provided match labels. [Method notes](docs/entity-extraction.md).

## What it scored

From the reports in `artifacts/laya-entity-pave-full/`:

| Measurement | Result |
| --- | --- |
| Extraction, PAVE test, all fields correct | 258/354 with Laya, 226/354 with the candidate rules alone |
| Matching gate on WDC validation | Best precision 0.6 (6 of 10 links) at the minimum support; the gate needs 0.99 |
| Auto-links on the WDC frozen test (160 offers) | 0: auto-linking stayed disabled |

## Why it was not used on the supplied data

1. **Nothing to extract.** Catalog and seller names are short generic phrases ("Garden Hose 50
   Feet"; at most 5 words in the seller file). There is rarely a model number or capacity to
   find, and the words themselves are the evidence.
2. **The capacity rule rejects an exact match.** The variant check required a storage size for
   any iPhone. The seller file has "iPhone 15 Pro" twice and the catalog has "iPhone 15 Pro"
   with no capacity, so the rule would have skipped an exact catalog match.
3. **WDC titles do not resemble this catalog.** Weights and thresholds fitted on long,
   attribute-rich web titles say little about short names that differ by spacing, accents or
   language. And on WDC itself the matcher never reached the precision gate.

The replacement, an exact step plus a Fellegi-Sunter model fitted on pairs built from the
supplied data, is described in [docs/training.md](../../docs/training.md).

## Contents

| Path | What it is |
| --- | --- |
| `training/` | Extraction and matching experiments, label files, the extraction notebook |
| `catalog_matching/` | The former runtime adapters, `laya.py` and `splink.py` |
| `artifacts/` | JSON reports of each experiment. The model checkpoints (several GB) were never committed. |
| `docs/entity-extraction.md` | The extraction method and results as written at the time |
