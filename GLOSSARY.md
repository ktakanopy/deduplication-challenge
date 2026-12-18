# Glossary

Terms as the code and the docs use them.

**Catalog product.** A row of `Product`: one sellable item.

**Seller entry.** One element of the input file (`SellerEntry` in `consolidate.py`): `Id`,
`SellerName`, `Name`, `Brand`, `Category`.

**Seller Id.** The entry's `Id`, stored as `SellerProductId`. An opaque string, unique only within
one seller.

**Link.** A row of `SellerProduct`: this seller offers this product under this seller Id.

**Normalized name.** The name with accents removed, case folded, quote and inch marks dropped and
whitespace collapsed (`normalize_name`).

**Exact step.** Step 1: an entry whose normalized name equals exactly one catalog product's, with
no brand conflict, links without the model.

**Brand conflict.** Both brands present and different after removing punctuation. A missing brand
is never a conflict.

**Candidate.** One of the 5 catalog products with the name most similar to the
entry's, by TF-IDF on trigrams.

**Trigram.** A piece of 3 letters in a row. "Router" contains `rou`, `out`, `ute` and `ter`.

**TF-IDF.** A way to weight those pieces: one found in few product names counts more than one
found in many.

**Comparison level.** The bucket a pair falls into for one field, such as "name Jaro-Winkler ≥
0.95" or "brand equal".

**m and u.** For a comparison level: how often it occurs among matching pairs (m) and among
non-matching pairs (u). Its weight is log2(m/u).

**Fellegi-Sunter model.** The scorer: prior log-odds plus the weight of each field's level,
turned into a match probability. Fitted with Splink, scored in plain Python.

**Matcher.** The fitted model plus the policy, stored in `artifacts/matcher.json`.

**Link threshold, new-product threshold.** The policy: link when the best score is at least 0.5;
create when it is below 0.1729; otherwise review.

**False merge.** Linking an entry to a different product. Treated as worse than a duplicate.

**Duplicate.** A new product created for an entry that already had one in the catalog.

**Status.** The outcome of one entry: `LINKED`, `ALREADY_LINKED`, `CREATED`, `NEEDS_REVIEW` or
`INVALID`.

**Judge.** The LLM (Claude Opus 5.5) that labelled pairs offline. Never called by the importer.

**Label by construction.** A label known from how the pair was built, such as a rewrite against
its source product.

**Select and stress halves.** The two halves of the validation products: select for choosing the
model and thresholds, stress for a held-out synthetic test.
