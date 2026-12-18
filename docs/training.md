# How the matcher was trained

For a shorter, plainer tour, read [evaluation.md](evaluation.md) first.

This page walks through the data science work behind `artifacts/matcher.json`: what the data
looked like, how labels were made when there were none, how the Splink model was fitted, how it
was chosen and thresholded, and what the results do and do not show.

Every number here comes from the executed notebook
[`evaluation/consolidation.ipynb`](../evaluation/consolidation.ipynb) (section numbers below
refer to it), from `artifacts/matcher.json`, from `python -m evaluation.pairs validate`, or from
a query on `data/`. **No label has been checked by a person.** Labels come from an LLM judge or
from how a pair was built; read every metric with that in mind.

## 1. Data analysis

Notebook section 1.

| | Rows | Missing brand | Missing category | Distinct names | Distinct categories |
| --- | ---: | ---: | ---: | ---: | ---: |
| Catalog products | 975 | 119 | 34 | 975 | 43 |
| Seller entries | 269 | 3 | 0 | 265 | 28 |

The entries come from 20 sellers. Names are short: entries have 3.5 words on average and 5 at
most; no two catalog products share a normalized name.

**How an entry differs from its catalog product.** Each entry against the product the gold file
says it is (see section 2), classified by what makes the names equal:

| Kind | Entries | Example entry | Catalog name |
| --- | ---: | --- | --- |
| Identical | 202 | Smartphone Galaxy S23 | Smartphone Galaxy S23 |
| Extra or edge spaces | 60 | `Smartphone  Galaxy S23` | Smartphone Galaxy S23 |
| Quote or inch-mark style | 3 | `Tablet iPad Pro 12.9''` | Tablet iPad Pro 12.9" |
| Different words (translation or cognate) | 2 | Roteador WiFi 6 TP-Link | Router WiFi 6 TP-Link |
| Accents | 1 | Câmera Canon EOS R6 | Camera Canon EOS R6 |
| No catalog product | 1 | Security Test Product | — |

So 266 of 269 entries are an exact match once names are normalized. The file is easy; the
model matters for the 3 others and for entries a future file may bring.

**Planted traps.** One seller repeats an `Id` (GardenStore, "Câmera Canon EOS R6" and "Camera
Canon EOS R6"); 3 `Id` values are malformed UUIDs; one brand is an SQL-injection probe; two
exact names have a differently spelled brand ("Levi's" against "Levis") or category ("Photo"
against "Photography"). How the importer handles each is in
[ambiguities.md](ambiguities.md).

**Hard negatives inside the catalog.** The different-product pairs whose names are closest by
trigram cosine are siblings: "Multivitamin Men" against "Multivitamin Women" (0.835), "iPhone 15
Pro" against "Phone Case iPhone 15 Pro" (0.791), "White Noise Machine" against "Sound Machine
White Noise" (0.789). These, not random pairs, are what a matcher has to separate.

**What the analysis ruled out.** The repository started with entity extraction (brand, model
number, capacity) trained on WDC-PAVE web product titles. These names have nothing to extract
beyond the words themselves, and its capacity rule would have refused "iPhone 15 Pro", an exact
catalog name, for lacking a storage size. That work is archived in
[`research/wdc-laya/`](../research/wdc-laya/README.md).

## 2. Data preparation

Notebook section 2; method and files in [`evaluation/data/README.md`](../evaluation/data/README.md);
code in `evaluation/pairs/`.

**Why labels had to be made.** `SellerProduct` is empty, so nothing says which entry is which
product. Fitting `m` and `u`, choosing thresholds, and measuring errors all need labelled pairs.

**Candidate generation.** `evaluation/pairs/candidates.py` ranks catalog products by
character-trigram cosine on lowercased, accent-stripped names. It is written separately from
the runtime code so the labels are not shaped by the importer's own retriever. The importer
weights trigrams with TF-IDF; these pairs use plain counts, and were not rebuilt when the importer
changed.

**Three sources of pairs** (seed 20261219):

| Source | How it was built | Label basis | Pairs |
| --- | --- | --- | ---: |
| `file` | Each of the 269 entries against its top 5 candidates | LLM judge, every pair | 1,345 |
| `catalog_neighbor` | Each catalog product against its 3 nearest others | Judge for nearest-neighbour pairs (768), `different` by construction for the rest (1,383): the catalog has no duplicate names | 2,151 |
| `synthetic` | 500 train/valid products, 3 rewrites each, each paired with its source (`match`) and 2 neighbours (`different`) | Construction | 4,500 |

**The LLM judge.** Claude Opus 5.5 (`claude-opus-5-5`), acting directly as the labelling agent,
read 11 batch files of 2,113 pairs and wrote `match`, `different` or `unsure` with a one-line
rationale. It followed [`evaluation/pairs/judge_prompt.md`](../evaluation/pairs/judge_prompt.md)
(a translation is a match; a different model, size, gender or variant is not). It saw both
records only, never a score or rank. Each judged row stores the model id and the prompt's
SHA-256. It answered `unsure` 0 times and called none of the 768 judged catalog-neighbour pairs
a match.

**Synthetic rewrites.** Two rule-based rewrites per product (extra or edge spaces, accents,
quote style, brand case and punctuation, dropped brand, category synonym, name case) and one
judge-written rewrite: 167 word order, 167 abbreviation, 166 Portuguese. Their weakness: they
encode our guess at how sellers vary. The accent rule can produce unrealistic text ("Knífe").

**Split by product, not by pair.** Every catalog product is assigned to train, valid or test
(585 / 195 / 195). A pair takes the split of its candidate product. Synthetic pairs are never in
test. 1,785 rows where the entry text also appears in another split (590 `file`, 1,195
`catalog_neighbor`) are flagged `cross_split` and dropped from every fit and metric, leaving
6,211 pairs.

| Source | match | different | train | valid | test |
| --- | ---: | ---: | ---: | ---: | ---: |
| file | 268 | 1,077 | 829 | 237 | 279 |
| catalog_neighbor | 0 | 2,151 | 1,294 | 437 | 420 |
| synthetic | 1,500 | 3,000 | 3,366 | 1,134 | 0 |
| **all** (before dropping cross-split rows) | 1,768 | 6,228 | 5,489 | 1,808 | 699 |

**Gold answer per entry.** `gold_file.jsonl` gives each of the 269 entries its expected product:
266 by exact normalized name, 3 by the judge (the two Portuguese cognates, and the probe as a new
product).

**A second held-out set.** The real test split is easy: all 60 test positives are exact after
normalization, and both real cognates fell in train and valid. So the valid products were split
in two halves by product id. The **select** half (663 pairs, 216 matches) is used for model
choice and every threshold. The **stress** half is never tuned on and gives a synthetic stress
test.

**Human audit.** `evaluation/data/audit.csv` holds 52 pairs for a person to label (50 random
judged pairs and the 2 cognate matches). **None is filled in.** When it is,
`python -m evaluation.pairs apply-audit` prints the judge-to-human agreement and the notebook
picks the labels up. Until then the agreement rate is unknown.

## 3. Splink training

Notebook sections 4 and 5; code in `evaluation/fit.py`, levels in `src/catalog/matcher.py`.

**Model.** Fellegi-Sunter: each field of a pair falls into one comparison level; each level has
`m` (how often it occurs among matches) and `u` (how often among non-matches); the evidence is
`log2(m/u)` per field, added to the prior log-odds. Splink 4.0.17 does the fitting.

**Comparison levels.** The same function, `comparison_levels`, assigns levels at fit time and
at runtime.

| Field | Levels, first that applies | Why |
| --- | --- | --- |
| name | exact; Jaro-Winkler ≥ 0.95; ≥ 0.88; ≥ 0.75; else | Compared as sorted words without digits, so word order does not matter and numbers are not counted twice. 0.95 catches one-letter edits, 0.88 abbreviations and cognates, 0.75 loose overlap. |
| numbers | none on either side; same set; else | A different number is a different model or size. |
| brand | missing; equal after removing punctuation; else | A missing brand is common and says nothing. |
| category | missing; equal; else | Free text, weak evidence. |

**Fit set.** The train split without cross-split rows and without 80 Portuguese positives that
share no word of three or more letters with their product: 4,638 pairs, 1,204 matches. Those 80
cannot be recognised by any string comparison; kept, they teach the model that names may
disagree completely when brand and category agree, which is how false merges happen.

**How `m`, `u` and the prior were estimated.**

- `m`: Splink's `estimate_m_from_pairwise_labels` on the 1,204 labelled matches.
- `u`: the level frequencies among the 3,434 labelled non-matches, with levels assigned by
  Splink. Those non-matches are retrieved neighbours, and the importer only ever scores
  retrieved top-5 candidates, so they are the population `u` must describe. Splink's usual
  estimate from random record pairs was also fitted for comparison (below).
- Prior: the match rate among the labelled fit pairs, 0.2596.
- Levels never observed get a floor of 1e-4 on `m` and `u`, so no weight is infinite.

With all three taken from labelled pairs, the model is naive Bayes on candidate pairs.

**Fitted weights** (`log2(m/u)`; a missing field weighs 0):

| Field | Level | m | u | Weight | Weight with random-pair u |
| --- | --- | ---: | ---: | ---: | ---: |
| name | exact | 0.8347 | 0.00010 | 13.03 | 8.99 |
| name | JW ≥ 0.95 | 0.0365 | 0.00010 | 8.51 | 8.51 |
| name | JW ≥ 0.88 | 0.0731 | 0.02853 | 1.36 | 7.71 |
| name | JW ≥ 0.75 | 0.0249 | 0.12578 | −2.34 | 3.35 |
| name | else | 0.0307 | 0.84549 | −4.78 | −5.02 |
| numbers | same | 0.9846 | 0.05355 | 4.20 | 7.18 |
| numbers | else | 0.0154 | 0.94645 | −5.94 | −6.01 |
| brand | equal | 0.9999 | 0.06440 | 3.96 | 8.03 |
| brand | else | 0.0001 | 0.93560 | −13.19 | −13.28 |
| category | equal | 0.8926 | 0.29662 | 1.59 | 4.06 |
| category | else | 0.1074 | 0.70338 | −2.71 | −3.14 |

Reading the largest weights: an exact name (+13.03) almost settles a pair on its own. A brand
conflict (−13.19) almost rules a pair out: no labelled match had two different brands. A shared
brand is worth only +3.96 here, against +8.03 with random-pair `u`, because neighbours often
share a brand (u = 0.064) while random pairs almost never do. That difference is the reason for
taking `u` from neighbours.

**Refit.** Labels are read from `evaluation/data/pairs.jsonl`; no API key is needed.

```bash
uv sync --locked --extra evaluation
uv run --extra evaluation jupyter nbconvert --to notebook --execute --inplace \
  evaluation/consolidation.ipynb        # rewrites artifacts/matcher.json
```

To rebuild the pairs themselves: `uv run --extra evaluation python -m evaluation.pairs build`,
then `finalize` (see `evaluation/data/README.md`). `build` regenerates
`pairs_unlabelled.jsonl`, which is not committed, byte for byte; `finalize` and `apply-audit`
need it, so run `build` first in a fresh clone.

## 4. Model comparison and thresholds

Notebook sections 5 and 6.

**Three models on the select half**, each behind the same exact step and each with its own link
threshold (the lowest score whose precision stays at least 0.99 over at least 20 links):

| Model | Average precision | Link threshold | Precision | Recall |
| --- | --- | ---: | --- | --- |
| A, exact name only | 0.791 [0.748, 0.834] | 1.0 | 1.000 | 0.690 [0.628, 0.755] |
| B, one Jaro-Winkler threshold | 0.926 [0.901, 0.949] | 0.8556 | 0.994 [0.981, 1.000] | 0.778 [0.723, 0.830] |
| Splink | 0.997 [0.994, 0.999] | 0.3732 | 1.000 [1.000, 1.000] | 0.968 [0.943, 0.987] |

Intervals: 95% grouped bootstrap over entries, 1,000 resamples.

**Which model ships.** The rule: Splink ships only if it beats name similarity (model B) by
more than the paired bootstrap interval. Average precision, Splink minus B: 0.0716 [0.0491,
0.0958]. Splink ships.

**Where `u` comes from matters.** Splink with `u` from neighbours beats
Splink with random-pair `u` by 0.0028 [0.0011, 0.0047] average precision. On three probes, all
different products, random-pair `u` scores two as near-certain matches:

| Probe (all different products) | Splink (shipped) | Splink, random-pair u |
| --- | ---: | ---: |
| Vacuum Cleaner Upright (no brand) / Vacuum Cleaner Cordless, Dyson | 0.1729 | 0.9835 |
| Aspirador de Pó Sem Fio, Shark / Vacuum Cleaner Upright, Shark | 0.3732 | 0.9793 |
| Garden Tool Set, Samsung / Smartphone Galaxy S23, Samsung | 0.0096 | 0.4235 |

Refitting with the 80 untranslatable positives included moves the probes towards a link (the
Shark probe from 0.3732 to 0.6407), so they stay excluded.

**Thresholds.** A false merge hides a product from its seller and is hard to find; a duplicate
can be merged later. So the thresholds favour precision:

- **Link threshold 0.5.** The empirical rule gave 0.3732 (209 links, precision 1.0 on the
  select half). It is raised to a floor of 0.5: with a calibrated probability p, linking below
  0.5 costs more in expectation whenever a false merge costs at least as much as a missed link.
  The select half has few hard negatives, so its measured precision is optimistic. At 0.5 the
  select half has 194 correct links, 0 false merges, 22 missed (recall 0.898).
- **New-product threshold 0.1729.** The lowest score of any recoverable select match. Below it
  the entry creates a product; between it and 0.5 the entry goes to review. Counting the
  untranslatable rows would have pushed it to 0.0126.

## 5. Results

Notebook sections 7 to 9.

**Real test split, pairs at the link threshold** (judge labels, never used before this point):

| Set | Pairs | Matches | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Real test | 202 | 60 | 60 | 4 | 0 | 0.938 [0.877, 0.986] | 1.000 (exact CI [0.940, 1.000]) |
| Stress, synthetic rows | 531 | 177 | 165 | 0 | 12 | 1.000 (exact CI [0.978, 1.000]) | 0.932 [0.898, 0.966] |
| Stress, real rows | 97 | 31 | 31 | 0 | 0 | 1.000 | 1.000 |

The 4 test false merges are one same-brand pair, "Broom and Dustpan Set" against "Mop and Bucket
Set" (O-Cedar, 0.7645), in four rows. At entry level the exact step resolves it.

**Recall by kind of variation** (pairs, at the link threshold, select / stress halves): every
rule rewrite 1.000; word order 0.952 / 1.000; abbreviation 0.875 / 0.955; Portuguese 0.182 /
0.267. Among Portuguese positives, those sharing a word with the catalog name reach 0.357 (14
pairs), those sharing none 0.130 (23 pairs). Retrieval already loses part of these: the true
product is in the top 5 for 0.572 of Portuguese rewrites and for all of the others.

**Entry level on the real file.** The importer replayed with the matcher against the gold
answer: 268 correct links and 1 correct new product. Test entries: 60/60 correctly linked
(exact 95% CI [0.940, 1.000]). Exact name only: 266 correct links, 2 duplicates (the two
cognates), 1 correct new product. A second run with the matcher changes nothing.

**Entry level on the synthetic stress set** (177 rewrites, full policy, no writes): 165 correct
links, 8 to review, 4 duplicates, 0 false merges (exact 95% CI [0.000, 0.021]). The duplicates
and 7 of the reviews are Portuguese.

**Error analysis.** The 12 stress misses: 11 Portuguese (7 share no word with the catalog name)
and 1 abbreviation ("Planisphere Star Fndr"). With the name in the lowest level, agreeing brand
and category cannot lift a pair over 0.5, by design. The hardest negatives across all labelled
pairs score high: "Compression Shirt" against "Compression Shorts" 0.9923 (brand missing on
one side), "Hockey Stick Ice" against "Hockey Skates Ice" 0.9767, "Toaster Breville" against
"Juicer Breville" 0.9767.

## 6. Limitations

- **Labels are judge-only.** One model and one prompt labelled every real pair; the 52-pair
  audit is empty, so judge accuracy is unmeasured.
- **The real test set is small and easy.** 60 positives, all exact after normalization: it
  barely tests the model. The stress set is harder but synthetic.
- **Synthetic noise is our guess** at how sellers vary, not observed behaviour.
- **Non-cognate Portuguese is mostly missed** (pair recall 0.130). It becomes duplicates.
- **Close siblings score high.** The examples above show the model alone would merge them. On
  the supplied file the exact step protects against it. On a genuinely new
  product that resembles a catalog sibling the model could link wrongly; hand-made probes in
  [matching.md](matching.md#known-weaknesses-of-the-scorer) show "iPhone 14 Pro" linking to
  "iPhone 15 Pro" at 0.9996. The training pairs contained no non-match at the exact name level.
- **Independence assumption.** Fellegi-Sunter treats name, numbers, brand and category as
  independent given the label; brand and category are not. Thresholds come from measured
  precision, not from the probability scale alone.
- **Thresholds rest on a small select half** (663 pairs), by design, to keep the stress half
  untouched.
