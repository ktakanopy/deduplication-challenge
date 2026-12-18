# Matching at runtime

This page covers what the importer does with one entry, in `src/catalog/matcher.py` and
`match()` in `src/catalog/consolidate.py`. How the numbers were fitted and measured is in
[training.md](training.md).

## Normalization

`normalize_name` decomposes Unicode (NFKD), drops accents, casefolds, removes straight and
curly quotes, primes and backticks, and collapses whitespace:

| Seller wrote | Normalized | Catalog |
| --- | --- | --- |
| `Smartphone  Galaxy S23` | `smartphone galaxy s23` | Smartphone Galaxy S23 |
| `Tablet iPad Pro 12.9''` | `tablet ipad pro 12.9` | Tablet iPad Pro 12.9" |
| `Câmera Canon EOS R6` | `camera canon eos r6` | Camera Canon EOS R6 |

`normalize_brand` also removes punctuation and spaces, so `Levi's` equals `Levis`.
`brands_conflict` is true only when both brands are present and differ; a missing brand is
never a conflict.

## Step 1: exact step

The catalog is indexed by normalized name. If exactly one product has the entry's normalized
name and no conflicting brand, the entry links to it with score 1.0 and the model is not
consulted. If several products qualify, the entry goes to review. On the supplied file 266 of
269 entries are settled here.

## Step 2: retrieve 5 candidates

`Catalog.nearest` finds the 5 products with the most similar names:

1. Break each normalized name into trigrams, pieces of 3 letters. Spaces are added at both ends, so
   the start and end of the name count.
2. Weight each trigram with TF-IDF: `count × (ln((1 + products) / (1 + products with it)) + 1)`. A
   piece found in few names counts more than one found everywhere.
3. Compare the entry with every product by cosine: 1 means the same pieces, 0 means none in common.
4. Keep the top 5. Ties go to the lower id.

Trigrams survive spacing, accents and partial words, so "Roteador" still shares some with "Router".
The weights always use the current catalog, including products created earlier in the same file.

The notebook measured that the right product is in the top 5 for all 268 real entries that have
one, and for every rule, abbreviation and word-order rewrite, but for only 57% of the Portuguese
rewrites.

### Why TF-IDF on trigrams, and what would replace it

I compared other ways to find the candidates on the 1,500 synthetic entries, keeping the model and
thresholds fixed. "Found" means the right product is in the top 5.

| Method | Found | Portuguese found (166) |
| --- | ---: | ---: |
| Trigram cosine, every piece equal | 95.4% | 97 |
| BM25 on trigrams, SQLite FTS5 | 95.3% | 96 |
| **TF-IDF on trigrams (used)** | **95.3%** | **95** |
| 4-gram cosine | 95.1% | 93 |
| 2-gram cosine | 94.5% | 84 |
| BM25 on words, SQLite FTS5 | 93.8% | 74 |
| Jaro-Winkler against every name | 87.1% | 44 |

- **Why TF-IDF:** it is the standard way to rank text, and it stops common pieces such as "set" or
  "pro" from dominating as a catalog grows. On this small catalog it brings no gain: equal weights
  find 2 more of the 1,500. The final links are the same with both (1,358 right, 2 wrong).
- **For a larger catalog:** SQLite's own FTS5 index, with `tokenize='trigram'` and `ORDER BY rank`.
  It ranks with BM25, a refinement of TF-IDF, needs no new dependency, and was more than 10 times
  faster in this test with the same links. Only `Catalog` would change.
- **What none of them solves:** translations that share no letters with the English name. That
  needs multilingual embeddings, which I did not test.

These are one-off measurements; the script is not in the repository.

## Step 3: score each pair

`comparison_levels` puts each pair into one level per field. `match_probability` adds the
prior log-odds and the weight `log2(m/u)` of each level, then turns the total into a
probability: `p = 2^w / (1 + 2^w)`. The weights below are read from `artifacts/matcher.json`.

| Field | How it is compared | Levels and weights |
| --- | --- | --- |
| name | Normalized, words holding a digit removed, remaining words sorted, then Jaro-Winkler | exact +13.03, ≥0.95 +8.51, ≥0.88 +1.36, ≥0.75 −2.34, else −4.78 |
| numbers | Set of numbers in the normalized name | none on either side 0, same set +4.20, else −5.94 |
| brand | `normalize_brand` | missing 0, equal +3.96, else −13.19 |
| category | Same as brand | missing 0, equal +1.59, else −2.71 |

The prior weight is −1.51 (prior 0.2596, the match rate among labelled candidate pairs).
Example: "Roteador WiFi 6 TP-Link" against "Router WiFi 6 TP-Link" scores 0.9987 on the real run.

`jaro_winkler` is a plain-Python copy of the DuckDB function Splink uses; the notebook checked
it on all 7,996 labelled pairs (largest difference 1.1e-16).

## Step 4: decide

`decide` takes the scores best first. The policy in `artifacts/matcher.json`:

| Rule | Value | Outcome |
| --- | --- | --- |
| Best score below `new_threshold` | 0.1729 | `CREATED` |
| Best score at least `link_threshold` | 0.5 | `LINKED` |
| Anything else | | `NEEDS_REVIEW` |

Coarse levels can give two siblings of one brand the same score; a tie goes to the lower product
id. Why these values: [training.md, thresholds](training.md#4-model-comparison-and-thresholds).

## Step 5: write

`consolidate()` writes only `LINKED` and `CREATED` results. Before writing it looks up
`(SellerName, SellerProductId)`. If the seller already linked this Id to the same product the
status becomes `ALREADY_LINKED`; if to a different product, or the entry would create a new
one, it becomes `NEEDS_REVIEW` and nothing is written. A new product gets the seller's name with
whitespace collapsed, and the seller's brand and category as given.

## Known weaknesses of the scorer

Measured by running `match()` on hand-made entries against the supplied catalog:

| New entry (not in the catalog) | Linked to | Score |
| --- | --- | ---: |
| iPhone 14 Pro, Apple | iPhone 15 Pro (3) | 0.9996 |
| Smartphone Galaxy S24, Samsung | Smartphone Galaxy S23 (2) | 0.9996 |
| Processador AMD Ryzen 7 7700X, AMD | Processor AMD Ryzen 9 7950X (28) | 0.9899 |
| Hockey Stick Junior, Bauer | Hockey Stick Ice (803) | 0.9767 |

The first two land in the exact name level because words holding a digit are removed before
the name comparison; the numbers level (−5.94) cannot outweigh the name level (+13.03). No labelled
non-match in the fit set reached the exact name level, so its `u` sits at the smoothing floor
(1e-4). Also, the exact step refuses an exact name
with a different brand, but the model can then link it: "Jeans 501 Original" by Wrangler
against the same name by Levi's scores 0.9454. Two fixes are listed in the README: require the
numbers to agree before a model link, and veto a model link when both brands are present and
differ.
