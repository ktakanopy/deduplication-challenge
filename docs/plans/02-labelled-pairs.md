# Part 2: labelled pairs with an LLM judge

Read [the overview](00-overview.md) first. Its decisions and contracts are fixed.

## Goal

A committed, documented set of labelled entry-to-product pairs that part 3 fits and tests on. The
supplied data has no labels, so this part creates them and states how far they can be trusted.

## Paths

- **Owns:** `evaluation/pairs/` (code and prompts), `evaluation/data/` (outputs).
- **Reads only:** `data/catalog.db`, `data/ProductEntry.json`.
- **Leave alone:** `src/`, `tests/`, `training/`, `README.md`, `docs/`.
- Do not import from `src/catalog`. Part 1 is rewriting it in parallel. Candidate generation here
  is deliberately independent of the runtime retriever, so the labels are not shaped by it.

## Work

1. **Candidate generation** (`evaluation/pairs/candidates.py`). For a query name, return the top
   10 catalog products by character-trigram cosine on lowercased, accent-stripped names. Pure
   Python or scikit-learn. Deterministic.
2. **Three pair sources**, each written with a `source` tag:
   - `file`: every one of the 269 entries against its top 5 candidates. About 1,300 pairs.
   - `catalog_neighbor`: each catalog product against its 3 nearest other products. These are
     different products by construction of the catalog (it has no internal duplicates), so they
     are hard negatives such as "Vacuum Cleaner Upright" against "Vacuum Cleaner Cordless".
     Send each product's single nearest neighbour to the judge (symmetric pairs deduplicated):
     a pair the judge calls a match is a finding to report. Neighbours 2 and 3 are labelled
     `different` with `basis: construction` and are not judged.
   - `synthetic`: seller-style rewrites of catalog products, for training only. Generate two kinds
     per sampled product: rule-based noise that mirrors what the file shows (extra spaces, quote
     variants, accents, brand case and punctuation, dropped brand, category synonym), and
     judge-written rewrites (word order, abbreviation, Portuguese). Target about 1,500 positives
     across 500 products. Each is paired with its source product (match) and with that product's
     2 nearest neighbours (different).
3. **Judge** (`evaluation/pairs/judge_prompt.md` plus the labelling step). One fixed prompt. For
   each pair the judge sees both records' name, brand and category and returns
   `match`, `different` or `unsure` with a one-sentence rationale. The prompt defines "same
   product" as the same sellable item: a size, gender, pack count or model difference is
   `different`; language, spacing, punctuation and word order are not differences.
   The route (agent judges directly, or a script calls the API) follows the reviewer's answer in
   the overview. Either way record the model id and the prompt file's SHA-256 on every row.
   Judge the `file` and `catalog_neighbor` pairs blind: do not show the judge the similarity score.
   Every row carries `basis`: `judge` or `construction`. Synthetic pairs are labelled by
   construction (a rewrite matches its source product and differs from that product's neighbours)
   and are not judged. Judging means reading each pair, in batches of about 200. A similarity
   rule standing in for the judge is not acceptable for `basis: judge` rows.
4. **Gold file** (`evaluation/data/gold_file.jsonl`). One row per file entry: `entry_index`,
   the entry fields, `expected_product_id` (or `null` for a new product), `basis`
   (`exact_name`, `judge`, `human`). Derived from the `file` pairs.
5. **Human audit sheet** (`evaluation/data/audit.csv`). The pairs the user must check by hand:
   every `unsure`, every `file` pair labelled `match` whose names are not equal after
   normalization, every `catalog_neighbor` pair labelled `match`, and a random 50 of the rest,
   seeded. Columns: pair id, both records, judge label, rationale, empty `human_label`.
   Provide `python -m evaluation.pairs apply-audit` to merge a filled sheet back, set
   `human_verified`, and print judge-to-human agreement.
6. **Split.** Assign `train`, `valid` or `test` by catalog product id (the candidate side for
   negatives, the true product for positives), seeded, 60/20/20. Synthetic rows are never `test`.
   Check and assert that no product id appears in two splits.

## Output schema

`evaluation/data/pairs.jsonl`, one JSON object per line:

```json
{"pair_id": "file-0055-018", "source": "file", "split": "test", "group": 18,
 "entry": {"seller_name": "GardenStore", "seller_product_id": "e5e5…", "name": "Câmera Canon EOS R6", "brand": "Canon", "category": "Photography"},
 "candidate": {"product_id": 18, "name": "Camera Canon EOS R6", "brand": "Canon", "category": "Photography"},
 "label": "match", "rationale": "Same camera; only the accent differs.",
 "judge_model": "claude-opus-5-5", "prompt_sha256": "…", "human_verified": false}
```

Also write `evaluation/data/README.md`: how each source was built, counts by source, label and
split, the seed, and the known weakness that synthetic noise encodes our guess at how sellers
vary.

## Done when

- `pairs.jsonl`, `gold_file.jsonl`, `audit.csv` and the data README exist and are consistent:
  every `file` entry appears in the gold file, and split leakage is asserted to be zero.
- `python -m evaluation.pairs build` regenerates the unlabelled pairs byte-for-byte from the seed.
- The report back gives: counts by source, label and split; how many gold rows are not
  `exact_name`; the size of the audit sheet; and every `catalog_neighbor` pair judged `match`.
