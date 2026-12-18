# What the notebook does

A guided tour of [`evaluation/consolidation.ipynb`](../evaluation/consolidation.ipynb): what each
part does, what it concluded, and what changed because of it. The notebook itself has every
interval. How Laya and Splink were trained, in short, is in [training.md](training.md).

Two files have similar names:

| File | Role |
| --- | --- |
| `evaluation/consolidation.ipynb` | Offline. Trains and measures the model, and writes `artifacts/matcher.json` |
| `src/catalog/consolidate.py` | The importer. Scores with `matcher.json` and writes to the catalog |

## In short

1. 266 of the 269 entries match a catalog product by name alone, after cleaning the text.
2. For the rest, a model scores how likely it is that two records are the same product. The
   notebook trains it on 4,638 labelled pairs.
3. Three approaches were compared: exact names, name similarity, and Splink. Splink won.
4. With the model, the supplied file gives 268 correct links and 1 new product. With names only,
   2 products would be duplicated.

**The main caution:** no label was checked by a person, and the real test data is easy.

## What each section does

| Section | Question | Answer |
| --- | --- | --- |
| 1. The data | How do seller names differ from catalog names? | 202 are identical, 64 differ only in spaces, quotes or accents, 2 are in Portuguese, 1 is new |
| 2. Labels | Which pairs are the same product? | Nothing in the files says, so labels were made (below) |
| 3. Retrieval | Is the right product among the 5 candidates? | Always, except Portuguese rewrites (57%) |
| 4. Features | What is compared? | Name, numbers, brand and category |
| 5. Models | Which model is best? | Splink |
| 6. Thresholds | When to link, create or ask a person? | Link from 0.5, create below 0.173, review in between |
| 7. Test | Does it work on data it never used? | Yes on the real file; partly on Portuguese |
| 8. Errors | Where does it fail? | Translations, and sibling products of one brand |
| 9. Final run | Does the real importer agree? | Yes, and a second run changes nothing |
| 10. Portuguese | Can a local multilingual model help? (experiment) | Yes: adding LaBSE links 93 of 201 Portuguese names, against 53 with TF-IDF and Splink |
| 11. Similar products | Is "iPhone 14 Pro" kept apart from "iPhone 15 Pro"? | No: 35 of 45 such products link wrongly |
| 12. Harder data | Does balanced, harder data help? Splink or Laya? | Yes. LaBSE with Laya is right on 225 of 250 hard entries, against 128 with TF-IDF and Splink |
| 13. Limitations | What is not proven? | See the end of this page |

## How the training data was made

A training example is a **pair** (a seller entry and a catalog product) with a label, `match` or
`different`.

| Source | Pairs | Who labelled it |
| --- | ---: | --- |
| Each real entry with its 5 nearest products | 1,345 | An LLM, every pair |
| Each catalog product with its 3 nearest others | 2,151 | An LLM for 768; the rest are `different` because they are separate catalog products |
| Rewrites of catalog products (spaces, word order, abbreviations, Portuguese) | 4,500 | Known, because I know which product each rewrite came from |

That makes 7,996 pairs: 1,768 `match` and 6,228 `different`.

### How the LLM labelled pairs

Claude Opus 5.5 read 2,113 pairs: all 1,345 from the file, and 768 from the catalog. For each one it
wrote a label and a one-sentence reason. It saw only the name, brand and category of both records,
never a similarity score, so our own search could not influence it.

The question was: *would a shopper who orders one accept the other as exactly what they ordered?*
The full prompt is [`judge_prompt.md`](../evaluation/pairs/judge_prompt.md). In short:

| Still the same product | A different product |
| --- | --- |
| Another language | Another model, version or number |
| Spaces, case, accents, quote marks | Another size, capacity or count |
| Another word order | Men and women, adult and youth |
| Another category label | Another brand, or another type of product |

Three real answers:

| Seller entry | Catalog product | Label | Reason given |
| --- | --- | --- | --- |
| Roteador WiFi 6 TP-Link | Router WiFi 6 TP-Link | `match` | Roteador is Portuguese for router |
| Multivitamin Men (Centrum) | Multivitamin Women (One A Day) | `different` | Men's and women's, different brand |
| Multivitamin Men (Centrum) | Vitamin C 1000mg (Nature Made) | `different` | Multivitamin and vitamin C |

It could also answer `unsure`, but never did. It found no duplicates among the catalog pairs.

### How the synthetic pairs were made

The real file has only 2 hard matches, too few to learn from. So I took 500 catalog products (from
train and valid, never from test) and rewrote each one 3 times, as a seller might:

- **2 rewrites by code.** Each applies one or two random changes from this list:

  | Change | Example |
  | --- | --- |
  | Extra spaces, inside or at the ends | `Knife Set Professional` → `Knife Set  Professional` |
  | Accent | `Xbox Series X` → `Xbox Seriés X` |
  | Upper or lower case | `Robot Vacuum Roomba i7` → `robot vacuum roomba i7` |
  | Quote mark | `Portable Monitor ASUS 15.6"` → `Portable Monitor ASUS 15.6”` |
  | Brand case or punctuation | `BLACK+DECKER` → `BLACK & DECKER` |
  | Brand missing | `Samsung` → empty |
  | Category synonym | `Accessories` → `Acessórios` |

- **1 rewrite by the LLM**, of one kind per product:

  | Kind | Products | Example |
  | --- | ---: | --- |
  | Word order | 167 | `Monitor LG UltraWide 34"` → `LG UltraWide 34" Monitor` |
  | Abbreviation | 167 | `Knife Set Professional` → `Knife Set Pro` |
  | Portuguese | 166 | `Mouse Logitech MX Master` → `Mouse sem fio Logitech MX Master` |

Each of the 1,500 rewrites then became 3 pairs:

| Pair | Label | Pairs |
| --- | --- | ---: |
| The rewrite and its original product | `match` | 1,500 |
| The rewrite and the 2 products most similar to the original | `different` | 3,000 |

Nobody had to judge these: the label is known from how the pair was made. The random changes use a
fixed seed, so the same pairs come out every time.

### How the pairs were divided

1,785 pairs were dropped because the same entry text appeared in more than one
split, which would leak answers into the test. The 6,211 left were divided **by product**:

| Part | Pairs | Used for |
| --- | ---: | --- |
| Train | 4,718 | Learning the weights, after removing 80 pairs (below): 4,638 |
| Select | 663 | Choosing the model and the thresholds |
| Stress | 628 | Harder check, mostly synthetic. Never used to choose anything |
| Test | 202 | Final check on real data |

## The data files

All are in [`evaluation/data/`](../evaluation/data/README.md). "Code" is `evaluation/pairs/`, and "Claude"
is Claude Opus 5.5. No file has input from a person yet. The first two matter most:

| File | Rows | What it holds | Created by | Used for |
| --- | ---: | --- | --- | --- |
| [`pairs.jsonl`](../evaluation/data/pairs.jsonl) | 7,996 | Labelled **pairs**, 4,500 of them synthetic | Code and Claude (next table) | Training, choosing thresholds, measuring |
| [`gold_file.jsonl`](../evaluation/data/gold_file.jsonl) | 269 | Each real **entry** and the product it should link to. Nothing synthetic | Code, by exact name (266); Claude (3) | Checking the importer's final decision |
| [`audit.csv`](../evaluation/data/audit.csv) | 52 | Real pairs for a person to check | Code picked the pairs. The `human_label` column is still empty | Measuring how often Claude is right |
| [`judge_rewrites.jsonl`](../evaluation/data/judge_rewrites.jsonl) | 500 | Rewritten product names, all synthetic | Claude | Building the synthetic pairs |
| [`judge/batch_*.tsv`](../evaluation/data/judge) | 2,113 | The pairs to judge | Code | What Claude read |
| [`judge/labels_*.tsv`](../evaluation/data/judge) | 2,113 | A label and a reason for each pair | Claude | What Claude answered |
| [`portuguese_cases.jsonl`](../evaluation/data/portuguese_cases.jsonl) | 320 | Portuguese names for catalog products, all synthetic | Claude | Section 10 only |
| [`sibling_products.tsv`](../evaluation/data/judge/sibling_products.tsv) | 70 | 45 new products that look like a catalog product, and 25 that are the same one | Claude | Section 11 only |
| [`portuguese_scores.csv`](../evaluation/data/portuguese_scores.csv) | 8,865 | The scores of every model on the two files above and on 162 English rewrites | Code | Sections 10 and 11 |
| [`hard_pairs.txt`](../evaluation/data/judge/hard_pairs.txt) | 522 lines | Hard pairs: new products that look like an old one, and difficult ways to write the same one | Claude | Building the next file |
| [`iphone_entries.json`](../evaluation/data/iphone_entries.json) | 5 | iPhone-like entries in the importer's input format | Claude | Trying the strategies by hand |
| [`balanced_pairs.jsonl`](../evaluation/data/balanced_pairs.jsonl) | 1,727 | The same amount of pairs for each level of difficulty | Code | Section 12 only |
| [`balanced_candidates.csv`](../evaluation/data/balanced_candidates.csv), [`balanced_laya.csv`](../evaluation/data/balanced_laya.csv) | 4,526 and 1,727 | The candidates found by each search, and Laya's scores | Code | Section 12 only |

**Who created each pair in `pairs.jsonl`:**

| `source` | Pairs | Who chose or wrote the pair | Who gave the label |
| --- | ---: | --- | --- |
| `file` | 1,345 | Code: a real entry and its 5 nearest products | Claude |
| `catalog_neighbor` | 768 | Code: a product and its nearest other product | Claude |
| `catalog_neighbor` | 1,383 | Code: a product and its 2nd or 3rd nearest | Code: always `different` |
| `synthetic` | 3,000 | Code rewrote the name (1,000 rewrites) | Code: known from the original |
| `synthetic` | 1,500 | Claude rewrote the name (500 rewrites) | Code: known from the original |

Every row records this: `basis` and `judge_model` say who gave the label, and `generator` says who wrote
the synthetic entry.

The same real entry in the two main files, with fewer fields than the originals:

```json
// pairs.jsonl: is this entry the same as this candidate?
{"pair_id": "file-0057-0021", "source": "file", "split": "train",
 "entry": {"name": "Roteador WiFi 6 TP-Link", "brand": "TP-Link"},
 "candidate": {"product_id": 21, "name": "Router WiFi 6 TP-Link", "brand": "TP-Link"},
 "label": "match", "basis": "judge",
 "rationale": "Roteador is Portuguese for router; same TP-Link WiFi 6 router."}

// gold_file.jsonl: which product should this entry link to?
{"entry_index": 57, "name": "Roteador WiFi 6 TP-Link", "expected_product_id": 21, "basis": "judge"}
```

`basis` says where the answer came from: `judge` is the LLM, `construction` is how the pair was
made, and `exact_name` is an equal name after cleaning. An `expected_product_id` of `null` means a
new product.

**"Gold" does not mean checked by a person.** 266 of its 269 answers come from the exact-name rule
and 3 from the LLM. The importer uses almost the same rule, so getting those 266 right is expected.

## How the model was trained

For each field, Splink answers two questions by looking at the labelled pairs:

- **m:** how often does this happen when the products are the same?
- **u:** how often does it happen when they are different?

The weight is `log2(m / u)`. Example, same brand: it happens in 99.99% of matches and 6.4% of
non-matches, so the weight is +3.96. A different brand weighs −13.19.

To score a pair, add the weights to a starting value (−1.51, because only 26% of training pairs
are matches) and turn the sum into a probability. "Roteador WiFi 6 TP-Link" against "Router WiFi 6
TP-Link":

| Start | Similar name | Same numbers | Same brand | Same category | Total | Probability |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| −1.51 | +1.36 | +4.20 | +3.96 | +1.59 | 9.60 | 0.9987 |

The importer does this sum in plain Python. The notebook checked that it gives the same result as
Splink on 1,493 pairs.

## Conclusions, and what each one changed

| Finding | What changed |
| --- | --- |
| Splink has the best average precision on the select pairs: 0.997, against 0.926 for name similarity and 0.791 for exact names | Splink ships |
| On raw names, reordered words ("Drying Rack for Clothes") scored as very different | Words are sorted before names are compared |
| Splink's usual `u`, from random pairs, gave 0.98 to two pairs of different products. Random pairs rarely share a brand, so sharing one looked like strong proof | `u` comes from similar but different products, which is what the importer really compares |
| 80 Portuguese rewrites share no word with the original. They teach that names may differ completely if brand and category agree | Left out of training, but kept in every measurement |
| The importer's candidate search was changed to TF-IDF after the labelled pairs were made | Nothing else: the weights, the thresholds and every decision on the supplied file stayed the same |
| The data allowed linking from 0.373, but has few difficult pairs | The threshold was raised to 0.5, to be careful |
| Requiring a minimum gap between the best two candidates prevented no error | That rule was removed |

The last two lower the risk and the complexity; neither changes the result on the supplied file.

## Experiments after the first version

Sections 10 to 12 test Portuguese names and new products that look like an old one. The method and
the numbers are in their own report: [training.md](training.md). In short:

- With Splink, 35 of 45 new products like "iPhone 14 Pro" get a wrong link, because the training data has no
  such pair.
- With LaBSE to search and Laya to decide, right decisions on 250 hard entries go from 128 to 225, and
  wrong links from 83 to 3.

The importer now uses both by default
([models page](models.md#how-to-run-them)).

## Results

| Measurement | Result |
| --- | --- |
| Real file, with the model | 268 correct links, 1 correct new product |
| Real file, exact names only | 266 correct links, 2 duplicates, 1 correct new product |
| Test entries (real, never used before) | 60 of 60 correct |
| Stress entries (synthetic, never used before) | 165 of 177 linked, 8 to review, 4 duplicated, 0 wrong links |

Scoring the test **pairs** one by one gives 4 wrong links, all "Broom and Dustpan Set" against "Mop
and Bucket Set" from the same brand. In the importer the exact name settles them first.

## What this does not prove

- **The labels may be wrong.** One LLM judged them. The 52-pair sheet for a person to check is
  still empty.
- **One LLM did two jobs.** The same model judged the real pairs and wrote 500 of the rewrites, so the
  two sources are not fully independent.
- **The LLM had a hint.** Its prompt uses "Roteador" and "Router" as an example of a match, and that is
  one of the 2 hard cases in the real file.
- **The real test is easy.** All 60 entries already match by exact name, so it says little about
  the model.
- **The rewrites are my guess** of how sellers write, not real seller behaviour.
- **With `tfidf` and `splink`, sibling products can be linked wrongly.** A new "iPhone 14 Pro" would link to "iPhone 15 Pro"
  (0.9996). Of 45 new products I wrote to look like a catalog product, 35 link wrongly. The supplied
  file has no such case. The [next steps](next-steps.md) say what I would try.
- **With `tfidf` and `splink`, translations are mostly missed** when they share no word with the English
  name. The default, `labse` with `laya`, finds more of them, at the cost of about 3 GB of models.

## Run it again

It takes about a minute, needs no API key, and rewrites `artifacts/matcher.json`:

```bash
uv sync --locked --extra evaluation
uv run --extra evaluation jupyter nbconvert --to notebook --execute --inplace evaluation/consolidation.ipynb
```
