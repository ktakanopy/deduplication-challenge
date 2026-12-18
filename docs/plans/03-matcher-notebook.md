# Part 3: fit, evaluate and wire the matcher

Read [the overview](00-overview.md) first. Its decisions and contracts are fixed. Parts 1 and 2
are finished when this starts: read their code and `evaluation/data/README.md` before planning.

## Goal

One notebook that takes a reader from the raw data to a justified matching policy, a fitted
matcher the importer loads, and a final run on the supplied file.

## Paths

- **Owns:** `evaluation/` except `evaluation/pairs/` and `evaluation/data/`,
  `src/catalog/matching/learned.py`, `artifacts/matcher.json`, `tests/test_learned.py`.
- **May edit:** `src/catalog/cli.py` only to load `--matcher`; `pyproject.toml` to add an
  `evaluation` extra (pandas, scikit-learn, matplotlib, jupyter, splink).
- **Leave alone:** everything else in `src/catalog`, `training/`, `README.md`, `docs/`.

## Work

1. **Features** (`evaluation/features.py`). For an entry and a candidate, using
   `catalog.matching.normalization`:
   name Jaro-Winkler, name token Jaccard, name character-trigram cosine, numeric-token agreement
   (all numbers in both names equal, some differ, none present), brand agreement (equal, differ,
   one missing), category agreement (equal, differ, one missing). The same function is used for
   fitting and at runtime: put it where `learned.py` can import it without the `evaluation` extra.
2. **Models** (`evaluation/fit.py`), fitted on `train`, compared on `valid`:
   - Baseline A: exact normalized-name equality.
   - Baseline B: one threshold on name Jaro-Winkler.
   - Logistic regression on the features above.
   - Splink (Fellegi-Sunter) with comparison levels on the same fields. `m` from labelled
     matches, `u` from random sampling. Reuse ideas from the existing
     `src/catalog/matching/splink.py` and `training/fit_splink.py`, without Laya.
3. **Policy selection.** On `valid`, choose the link threshold as the lowest score with pair
   precision of at least 0.99 and at least 20 proposed links, the margin over the runner-up, and
   the new-product threshold as the highest score below which no validation match falls. State
   the cost argument from overview decision 4 next to the choice.
4. **Evaluation on `test`**, human-verified rows reported separately from judge-only rows:
   - Pair level: precision, recall, F1, precision-recall curve, calibration plot.
   - Entry level against `gold_file.jsonl`, replaying the importer on a copy of the catalog:
     correct links, false merges, duplicates created, entries sent to review.
   - Retrieval: share of entries whose true product is in the top 5.
   - Bootstrap 95% intervals on the headline numbers. The test set is small: say so.
5. **Error analysis.** Every false merge and every missed match on `test`, as a table with both
   records, the score and the feature values, and one paragraph on what the errors share. Then
   feature importance: logistic coefficients and Splink match weights side by side.
6. **Runtime scorer** (`src/catalog/matching/learned.py`). Loads `artifacts/matcher.json` and
   implements the scorer protocol. Whichever model ships (the reviewer's answer in the overview),
   the importer must not need the `evaluation` extra unless the answer is Splink. Exact
   normalized-name matches still short-circuit to 1.0 before the model runs.
7. **`artifacts/matcher.json`.** `model` (type and parameters), `policy` (`link_threshold`,
   `new_threshold`, `margin`, `top_k`), `fitted_on` (SHA-256 of `pairs.jsonl`, counts),
   `validation` (the metrics that justified the thresholds).
8. **Notebook** (`evaluation/consolidation.ipynb`), executed top to bottom and committed with
   outputs. Sections:
   1. The data: sizes, missing values, the variations and planted ambiguities found.
   2. Why there are no labels and how they were made, with judge-to-human agreement.
   3. Retrieval recall.
   4. Features and what each is for.
   5. The four models on validation.
   6. Threshold choice.
   7. Test results and intervals.
   8. Error analysis.
   9. Final run on the supplied file: counts by status, and the list of created and review
      entries.
   10. Limitations and what a production version would add.
   Prose in the notebook states what was decided and why. Keep cells short; logic lives in
   `evaluation/*.py`.

## Tests

`tests/test_learned.py`: the scorer loads the artifact; "Roteador WiFi 6 TP-Link" scores above
the link threshold against "Router WiFi 6 TP-Link"; "Multivitamin Men" against "Multivitamin
Women" and "Vacuum Cleaner Upright" against "Vacuum Cleaner Cordless" score below it; a malformed
artifact is a clear startup error. Update part 1's end-to-end test: with `--matcher`, `Product`
grows by exactly 1.

## Done when

- `uv run pytest -q` passes.
- `uv run --extra evaluation jupyter nbconvert --execute evaluation/consolidation.ipynb` runs
  clean from a fresh checkout with no API key.
- `catalog ingest --matcher artifacts/matcher.json` on a copy of the supplied files reports its
  status counts, and a second run changes nothing.
- The report back gives the validation table for the four models, the chosen thresholds, the test
  metrics with intervals, the final status counts, and every surprise.
