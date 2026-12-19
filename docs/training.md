# Training and evaluation

How the models were trained and measured, following the notebook
[`evaluation/consolidation.ipynb`](../evaluation/consolidation.ipynb) section by section: what each part does, the
exact numbers it printed, its charts, and what changed because of it.

![The first version missed Portuguese names and linked similar new products wrongly. Harder data and new models fixed most of it](images/experiments-flow.svg)

> **Read the numbers with care.** No label was checked by a person: they come from an LLM or from how a pair was
> built. The real test data is easy, and Claude wrote the hard cases for both training and testing.

- [How the notebook works](#how-the-notebook-works)
- [1. The data](#1-the-data)
- [2. Labelled pairs](#2-labelled-pairs)
- [3. Finding the candidates](#3-finding-the-candidates)
- [4. What is compared](#4-what-is-compared)
- [5. Choosing the model: Splink](#5-choosing-the-model-splink)
- [6. Splink's limits](#6-splinks-limits)
- [7. Data the model never saw](#7-data-the-model-never-saw)
- [8. Where it fails](#8-where-it-fails)
- [9. The real importer](#9-the-real-importer)
- [10. Experiment 1: Portuguese names](#10-experiment-1-portuguese-names)
- [11. Experiment 2: new products that look like an old one](#11-experiment-2-new-products-that-look-like-an-old-one)
- [12. Experiment 3: harder, balanced data, and Laya](#12-experiment-3-harder-balanced-data-and-laya)
- [When the limit cannot help: numbers written as words](#when-the-limit-cannot-help-numbers-written-as-words)
- [What did not work](#what-did-not-work)
- [What this does not prove](#what-this-does-not-prove)
- [Files and how to run again](#files-and-how-to-run-again)

## How the notebook works

The notebook trains Splink, measures it, and writes `artifacts/matcher.json`. Sections 10 to 12 are the experiments
that led to LaBSE and Laya. It reads the large models' scores from files saved by `evaluation/portuguese.py` and
`evaluation/balanced.py`, so it runs in about a minute without downloading anything.

| File | Role |
| --- | --- |
| `evaluation/consolidation.ipynb` | Offline. Trains and measures, and writes `artifacts/matcher.json` |
| `src/catalog/consolidate.py` | The importer. Reads the artifacts and writes to the catalog |

**The metrics used:**

| Metric | Question it answers |
| --- | --- |
| Precision | Of the links made, how many are right? |
| Recall | Of the links that should exist, how many were made? |
| F1 | One number for both: their harmonic mean |
| Average precision (AP) | How well the score ranks right pairs above wrong ones, over every threshold. 1 is perfect |
| AUC | The chance that a right pair scores above a wrong one. 0.5 is guessing |
| Calibration | Does a score of 0.7 mean the pair is right 70% of the time? |

**How to read the brackets.** In `0.997 [0.994, 0.999]`, 0.997 is the measured value, and the brackets are a 95%
interval: where the value would likely fall on another sample of the same kind. The groups are small, so the
intervals show how far to trust each number. They come from one of two methods, and each table or line with
intervals says which:

| Method | How it works | Used for |
| --- | --- | --- |
| Bootstrap | Draw the entries again at random, with repeats, 1,000 times, and compute the metric each time. The interval holds the middle 95% of those values. Whole entries are drawn, not single pairs, because the 5 pairs of one entry share its text and are not independent | Average precision, F1, the difference between two models, and precision and recall on pairs |
| Clopper-Pearson | Computed from the binomial distribution, for counts like "60 right out of 60". The bootstrap cannot show doubt when a result is 0% or 100%: it gives [1, 1]. This method can: 60 of 60 gives [0.940, 1.000], so the true rate may be as low as 94% | Counts of whole entries, such as 60 of 60 right or 0 wrong links in 177, and the share of products found by the search |

The intervals only cover the doubt that comes from having few examples. They do not cover wrong labels, or real
sellers writing differently from the test cases. The random seed is fixed (20261219), so every run of the notebook
gives the same numbers.

## 1. The data

|  | Rows | Missing brand | Missing category | Distinct names | Distinct categories |
| --- | ---: | ---: | ---: | ---: | ---: |
| Catalog products | 975 | 119 | 34 | 975 | 43 |
| Seller entries | 269 | 3 | 0 | 265 | 28 |

How each entry differs from its catalog product:

| Difference | Entries | Example |
| --- | ---: | --- |
| Identical | 202 | Smartphone Galaxy S23 |
| Extra spaces | 60 | `Smartphone  Galaxy S23` |
| Quote mark | 3 | `Tablet iPad Pro 12.9''` |
| Different words (Portuguese) | 2 | Roteador WiFi 6 TP-Link / Router WiFi 6 TP-Link |
| Accents | 1 | Câmera Canon EOS R6 |
| No catalog product | 1 | Security Test Product |

The file also has a repeated seller Id (GardenStore sends the Canon camera twice), 3 Ids that are not valid UUIDs, a
brand that holds SQL (`TestBrand'; SELECT 1; --`), and brands or categories spelled differently (`Levi's` / `Levis`,
`Photo` / `Photography`).

**Conclusion.** Cleaning the text settles 266 of the 269 entries. A model is needed for the 2 Portuguese names, and
for future files.

## 2. Labelled pairs

Nothing says which entry is which product: the link table is empty. So I made **pairs**, a seller entry and a
catalog product, labelled `match` or `different`.

| Source | Pairs | Who gave the label |
| --- | ---: | --- |
| Each real entry with its 5 nearest products | 1,345 | An LLM, every pair |
| Each catalog product with its 3 nearest others | 2,151 | An LLM for 768. The rest are `different`, because they are separate catalog products |
| Rewrites of catalog products | 4,500 | Known from how they were made |

That makes 7,996 pairs: 1,768 `match` and 6,228 `different`.

**How the LLM labelled.** Claude Opus 5.5 read 2,113 pairs and wrote a label and a reason for each. It saw only the
name, brand and category of both products, never a score. The question was: *would a shopper who orders one accept
the other as exactly what they ordered?* The prompt is [`judge_prompt.md`](../evaluation/pairs/judge_prompt.md).

| Still the same product | A different product |
| --- | --- |
| Another language | Another model, version or number |
| Spaces, case, accents, quote marks | Another size, capacity or count |
| Another word order | Men and women, adult and youth |
| Another category label | Another brand, or another type of product |

**How the rewrites were made.** 500 catalog products from train and valid, each rewritten 3 times: twice by code
(extra spaces, accents, case, quote marks, brand punctuation, missing brand, category synonym) and once by the LLM
(word order, abbreviation or Portuguese). Each rewrite became 3 pairs: its own product (`match`) and the 2 most
similar others (`different`).

**How the pairs were divided.** By product, so no product is in two parts. 1,785 pairs were dropped because the same
entry text appeared in two parts, which would leak answers.

| Part | Pairs | Matches | Used for |
| --- | ---: | ---: | --- |
| Train | 4,718 | 1,284 | Learning the weights |
| Select | 663 | 216 | Choosing the model and the limits |
| Stress | 628 | 208 | Measuring the choices on pairs that did not help make them |
| Test | 202 | 60 | The final check on real data |

Select and stress are the two halves of the valid part, split at random by product, so they hold the same kind of
pairs. They are kept apart on purpose: a model and a limit chosen on some pairs always look good on those same pairs.
Stress measures the choices on pairs that did not help make them. The real test cannot do this job, because it is too
easy: all 60 of its matches are equal after cleaning. A 52-pair sheet for a person to check is ready in
`evaluation/data/audit.csv`, but still empty.

## 3. Finding the candidates

The importer scores only the 5 nearest products, so if the right one is not among them, no model can find it. With
TF-IDF, how often is it there?

| Entries | Right product in the top 5 |
| --- | ---: |
| Real file (268 entries with a product) | 100% |
| Rewrites: rules (1,000) | 100% |
| Rewrites: abbreviation (167) | 100% |
| Rewrites: word order (167) | 100% |
| Rewrites: Portuguese (166) | **57.2%** |

**Conclusion.** TF-IDF is enough, except for Portuguese: "Escova de Limpeza com Cabo" and "Scrub Brush with Handle"
share almost no letters. Section 10 tests LaBSE for this.

## 4. What is compared

Four fields, after cleaning the text. For Splink, each field falls into one level:

| Field | Levels | Why |
| --- | --- | --- |
| Name | same words; Jaro-Winkler 0.95 or more; 0.88 or more; 0.75 or more; else | Words are sorted first, so word order does not matter. Words with digits are left out, so numbers do not count twice |
| Numbers | missing; same; else | "Ryzen 7" and "Ryzen 9" are different products |
| Brand | missing; same; else | Two brands almost always mean two products |
| Category | missing; same; else | Weak: people write categories freely |

On the training pairs, matches are much more alike:

| | Different | Match |
| --- | ---: | ---: |
| Name, Jaro-Winkler (average) | 0.642 | 0.923 |
| Name, shared words (Jaccard) | 0.152 | 0.865 |
| Same brand | 4.7% | 81.0% |
| Two different brands | 68.1% | **0%** |
| Same numbers | 1.6% | 21.3% |
| Same category | 27.8% | 88.2% |

The name similarity is written in plain Python. It gives the same value as DuckDB's, which Splink uses: the largest
difference over 7,996 pairs is 1.1e-16.

## 5. Choosing the model: Splink

Three models were compared on the 663 select pairs. In all of them an equal name is a sure match.

| Model | Idea |
| --- | --- |
| A | Link only equal names |
| B | Link names that are similar enough (Jaro-Winkler) |
| Splink | Give each field level a weight, add them up, turn the sum into a probability |

**How Splink learns.** For each level it counts how often it happens among matches (**m**) and among different
products (**u**). The weight is `log2(m / u)`. It learned from 4,638 pairs, 1,204 of them matches. 80 Portuguese
matches that share no word were left out, because they teach that names can be completely different, which causes
wrong links. The starting probability is 0.26, the share of matches.

| Field | Level | m | u | Weight |
| --- | --- | ---: | ---: | ---: |
| Name | same words | 0.8347 | 0.0001 | +13.03 |
| | Jaro-Winkler ≥ 0.95 | 0.0365 | 0.0001 | +8.51 |
| | ≥ 0.88 | 0.0731 | 0.0285 | +1.36 |
| | ≥ 0.75 | 0.0249 | 0.1258 | −2.34 |
| | else | 0.0307 | 0.8455 | −4.78 |
| Numbers | same / else | 0.9846 / 0.0154 | 0.0536 / 0.9465 | +4.20 / −5.94 |
| Brand | same / else | 0.9999 / 0.0001 | 0.0644 / 0.9356 | +3.96 / −13.19 |
| Category | same / else | 0.8926 / 0.1074 | 0.2966 / 0.7034 | +1.59 / −2.71 |

A missing field weighs 0.

![Bar chart of Splink's weight per level: same name +13, different brand −13, the others between −6 and +8.5](images/notebook/splink-weights.png)

**The comparison.** The scores are on different scales: A gives only 0 or 1, B is a name similarity, and Splink is a
probability. So each model gets its own threshold, found the same way: sort the pairs from the highest score down,
link everything above each point, and stop where fewer than 99% of the links would be right. A threshold must make
at least 20 links, and every stricter threshold must also keep 99%, so a lucky streak cannot set it.

Two columns answer two different questions:

- **Average precision: how good is the score overall?** It looks at every possible threshold, including ones the
  importer would never use, such as one that links half the pairs wrongly.
- **Recall at 99% precision: how useful is the model in practice?** A wrong link is the worst mistake, so the
  importer can only work where links are almost always right. This column fixes that rule, at most 1 wrong link
  in 100, and measures how many of the right links each model still makes. Splink makes 97% of them; A makes 69%,
  and the other 31% become duplicates.

A model can have a good average precision and still be weak at 99% precision, if its best scores mix right and
wrong pairs. That is why both are shown.

| Model | Average precision | Recall at 99% precision | Threshold | Precision | Recall | F1 |
| --- | --- | ---: | ---: | --- | --- | --- |
| A | 0.791 [0.748, 0.834] | 0.690 | 1.0000 | 1.000 | 0.690 [0.628, 0.755] | 0.816 [0.771, 0.860] |
| B | 0.926 [0.901, 0.949] | 0.778 | 0.8556 | 0.994 [0.981, 1.000] | 0.778 [0.723, 0.830] | 0.873 [0.836, 0.906] |
| **Splink** | **0.997 [0.994, 0.999]** | **0.968** | 0.3732 | 1.000 | 0.968 [0.943, 0.987] | 0.984 [0.971, 0.993] |

Intervals: bootstrap over entries. A precision of 1.000 has no interval, because every bootstrap sample also
gives 1.000.

![Precision against recall on the select pairs: A stops at recall 0.69, B drops below 0.92 precision after recall 0.78, Splink keeps precision 1 up to recall 0.97](images/notebook/model-choice-pr.png)

**Is Splink worth its complexity?** Only if the whole interval of the difference is above zero. Average precision,
Splink minus B: **0.0716 [0.0491, 0.0958]** (bootstrap). It is, so Splink ships.

**Two training choices, tested.** The last three rows are pairs of *different* products, so lower is better.

| | Splink as shipped | With the Portuguese names put back | With `u` from random pairs |
| --- | ---: | ---: | ---: |
| Average precision, select | 0.9973 | 0.9969 | 0.9945 |
| Vacuum Cleaner Upright (no brand) / Vacuum Cleaner Cordless, Dyson | 0.17 | 0.21 | **0.98** |
| Aspirador de Pó Sem Fio, Shark / Vacuum Cleaner Cordless, Dyson | 0.37 | 0.64 | **0.98** |
| Garden Tool Set, Samsung / Smartphone Galaxy S23 | 0.01 | 0.03 | 0.42 |

**Conclusion.** `u` comes from similar products, not random ones: two random products rarely share a brand, so
sharing one looked like strong proof. The Portuguese names stay out of training.

## 6. Splink's limits

The model gives a probability. Two limits turn it into a decision: link at or above the first, create below the
second, and send the cases in between to a person.

- **Link from 0.5.** The data allowed 0.373 (209 links, all right), but it has few hard pairs, so I raised it. Below
  0.5 a pair is more likely different than the same. At 0.5 on the select pairs: 194 right links, 0 wrong, 22
  missed (precision 1.000, recall 0.898, F1 0.946).
- **Create below 0.173.** The lowest score of a true match, not counting the Portuguese names left out of training.

Replayed as the importer would decide, the 216 select entries give 194 links and 0 wrong links.

![Left: histogram of Splink scores, different products near 0, matches near 1, with the limits 0.173 and 0.5. Right: calibration curve above the diagonal](images/notebook/thresholds-scores-calibration.png)

**Reading the charts.** Left: the two labels are well apart, with a few matches between the limits. Right: the curve
is above the diagonal, so pairs match more often than the score says. Splink is cautious, but with few pairs, so I
trust the measured results more than the exact probability.

The importer adds the saved weights in plain Python, without Splink. Over 1,493 pairs it gives the same probability:
largest difference 1.1e-16. A test in `tests/test_matching.py` keeps it that way.

## 7. Data the model never saw

Pairs scored one by one at the 0.5 limit, without the importer's exact-name step. `tp` is a right link, `fp` a
wrong link, `fn` a missed one.

| Pairs | Pairs | Matches | tp | fp | fn | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Real test | 202 | 60 | 60 | 4 | 0 | 0.938 [0.877, 0.986] | 1.000 | 0.968 [0.934, 0.993] |
| Stress, rewrites | 531 | 177 | 165 | 0 | 12 | 1.000 | 0.932 [0.898, 0.966] | 0.965 [0.946, 0.983] |
| Stress, real | 97 | 31 | 31 | 0 | 0 | 1.000 | 1.000 | 1.000 |

Intervals in the table: bootstrap over entries. The same real test counts with Clopper-Pearson: precision 60 of
64 [0.848, 0.983], recall 60 of 60 [0.940, 1.000].

![Precision-recall on the real test and on the synthetic stress pairs, both near the top right corner, and the calibration on the stress pairs, above the diagonal](images/notebook/held-out-pr-calibration.png)

**Recall by kind of rewrite**, at the 0.5 limit:

| Kind | Select | Stress |
| --- | ---: | ---: |
| Portuguese | 4 of 22 (0.18) | 4 of 15 (0.27) |
| Abbreviation | 21 of 24 (0.88) | 21 of 22 (0.95) |
| Word order | 20 of 21 (0.95) | 22 of 22 (1.00) |
| Real file, spaces, accents, case, brand changes, category synonyms | 1.00 | 1.00 |

Portuguese matches that share a word with the English name: recall 0.357 (14 pairs). That share none: 0.130 (23
pairs).

**Whole entries, through the importer:**

- Real test: **60 of 60** correct (Clopper-Pearson [0.940, 1.000]).
- Stress rewrites: 165 linked, 8 to a person, 4 duplicates, **0 wrong links in 177** (Clopper-Pearson [0.000,
  0.021]). The duplicates and 7 of the 8 reviews are Portuguese.

## 8. Where it fails

- **The 4 wrong links on the real test** are all "Broom and Dustpan Set" against "Mop and Bucket Set" (O-Cedar, score
  0.76): same brand, same category, fairly similar names. In the importer the exact name settles them first.
- **11 of the 12 missed links on stress** are Portuguese names that look nothing like the English one. Sharing brand
  and category is not enough to link, on purpose: many different products share both.
- **The most dangerous pairs** are different products with high scores: "Compression Shirt" / "Compression Shorts"
  (0.99), "Hockey Stick Ice" / "Hockey Skates Ice" (0.98), "Toaster Breville" / "Juicer Breville" (0.98). A truly new
  product that looks like a catalog one may be linked wrongly. Sections 11 and 12 measure this.

## 9. The real importer

The supplied file, through the real importer, with names only and with Splink:

| Status | Names only | Splink, run 1 | Splink, run 2 |
| --- | ---: | ---: | ---: |
| LINKED | 265 | 267 | 0 |
| ALREADY_LINKED | 1 | 1 | 269 |
| CREATED | 3 | 1 | 0 |
| Product rows after | 978 | 976 | 976 |

Against the expected answers, Splink gives 268 right links and 1 right new product. Names only would duplicate the
2 Portuguese entries. The second run writes nothing.

## 10. Experiment 1: Portuguese names

**What I tested.** The catalog is in English, but sellers may write in Portuguese. Can a model that runs on our own
machine match the two? Claude wrote 320 Portuguese names: 119 to choose limits (`tune`) and 201 to measure
(`report`). A third have no brand, against 1% in the real file.

**Search: is the right product among the candidates?**

| Search | Tune (119) | Report (201) | English rewrites (162) |
| --- | --- | --- | --- |
| TF-IDF | 58.8% [49.4, 67.8] | 62.2% [55.1, 68.9] | 100% |
| MiniLM | 69.7% | 71.6% [64.9, 77.8] | 100% |
| e5-small | 76.5% | 78.1% [71.7, 83.6] | 100% |
| **LaBSE** | **95.0%** | **93.5% [89.2, 96.5]** | 100% |
| TF-IDF + LaBSE | 95.8% | 93.5% | 100% |

Intervals: Clopper-Pearson, in percent, because each cell is a count of names found, such as 125 of 201.

**Score: does it tell right from wrong?** Average precision on the report pairs. Guessing gives 0.055.

| Splink | MiniLM | e5-small | LaBSE | Laya, as published | Laya, trained |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.809 | 0.507 | 0.688 | **0.864** | 0.047 | 0.801 |

**Decisions on the 201 report names**, with a second model that may link when Splink does not:

| Option | Right links | To a person | Duplicates | Wrong links |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF + Splink (before) | 53 | 54 | 93 | 1 |
| LaBSE search, Splink decides | 56 | 94 | 50 | 1 |
| LaBSE search, LaBSE second opinion | **93** | 65 | **41** | 2 |
| LaBSE search, trained Laya second opinion | 70 | 80 | 50 | 1 |

**Conclusion.** Search with LaBSE. Laya as published is no better than guessing, so it must be trained. A warning
came out of this: with the right product hidden, 8 of 162 English rewrites linked to a similar product, such as
"Toaster Breville" to "Juicer Breville".

## 11. Experiment 2: new products that look like an old one

**What I tested.** The catalog has "iPhone 15 Pro". A seller sends "iPhone 14 Pro", a new product. Claude wrote 70
cases: 25 new products that differ by a number, 20 that differ by a word ("iPhone 15 Pro Max"), and 25 catalog
products written another way, which must link.

**TF-IDF + Splink:**

| Cases | Right link | Right new | Duplicate | To a person | Wrong link |
| --- | ---: | ---: | ---: | ---: | ---: |
| Differ by a number (25) | 0 | 6 | 0 | 0 | **19** |
| Differ by a word (20) | 0 | 2 | 0 | 2 | **16** |
| Same product (25) | 23 | 0 | 2 | 0 | 0 |

35 of the 45 new products get a wrong link. "iPhone 14 Pro" scores 1.000 against "iPhone 15 Pro".

**Is Splink overfitting?** No: its share of mistakes is the same on pairs it trained on (2.50%) and pairs it never saw
(2.55%). The data is too easy: very few training pairs are different products with the same brand and a similar
name, and none differs only by a model number.

**Can another score see the difference?** AUC between the same product written another way and the new look-alike:

| | Splink | MiniLM | e5-small | LaBSE | Laya, as published | Laya, trained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Differ by a number | 0.57 | 0.51 | 0.78 | 0.79 | 0.95 | **0.99** |
| Differ by a word | 0.71 | 0.74 | 0.72 | 0.82 | 0.86 | **0.92** |

The trained Laya gives 0.05 to "iPhone 14 Pro" and 0.95 to "Celular iPhone 15 Pro", but 0.94 to "iPhone 15 Pro Max".

**Conclusion.** Laya reads which number or word changed; Splink only sees how alike two names are. Used as a check
on Splink, Laya cut these wrong links from 35 to 8. But about half of these cases come from products used to train
Laya, so experiment 3 tests it again on products it never saw.

## 12. Experiment 3: harder, balanced data, and Laya

**What I tested.** Do harder training data and Laya fix the mistakes of experiments 1 and 2?

**The balanced data is a stratified sample.** I split the pairs into 7 levels of difficulty and took the same number
from each: 150 for training, 50 to choose limits, 50 to test (27 in one level). Inside a level, the hand-written hard
pairs come first, the rest are drawn at random. A simple random sample would be almost all easy pairs, which is what
went wrong before. No product is in two parts, and none of the products behind the 70 cases of experiment 2.

| Level | Train | Valid | Test | Example |
| --- | ---: | ---: | ---: | --- |
| Different 1: nothing similar | 150 | 50 | 50 | Wrls Earbuds AirPods Pro / Wireless Charger Pad |
| Different 2: same brand or similar name | 150 | 50 | 27 | Tie Silk Striped / Selfie Stick Tripod |
| Different 3: another number | 150 | 50 | 50 | Stainless Steel 20oz Thermos / Thermos Stainless Steel 40oz |
| Different 4: another word | 150 | 50 | 50 | Phone Case Samsung Galaxy Fold / Phone Case Samsung Galaxy |
| Match 1: same name | 150 | 50 | 50 | Car  Bluetooth Adapter / Car Bluetooth Adapter |
| Match 2: written another way | 150 | 50 | 50 | All-Weather Floor Mats WeatherTech / Floor Mats All-Weather |
| Match 3: in Portuguese | 150 | 50 | 50 | Tênis de Corrida em Trilha Salomon / Trail Running Shoes Salomon |

![Three sources of pairs go through a stratified sample into train, validation and test. Train teaches Laya, validation chooses the limit, test measures it](images/training-flow.svg)

**How Laya was trained.** The published multilingual Laya, taught with 3 passes over the 1,050 training pairs (450
same, 600 different). The settings are in `train_laya`, in [`evaluation/portuguese.py`](../evaluation/portuguese.py),
and the command is step 3 of the [setup](../README.md#setup). One setting mattered most: with the default training
loss, nearly every answer was 0 or 1, so no limit could separate sure links from doubtful ones. The output of a
fresh training, about 1 minute on a MacBook with an M4 Pro chip:

```text
training Laya on 1050 pairs (450 matches)
train items 945, calibration items 105, eval items 105 (calibration_slice), skipped {}, device mps
optimizer budget: 945 train item(s), effective batch up to 32 (micro_batch 16 x grad_accum 2), 90 optimizer updates over 3 epoch(s)
epoch 1/3 mean loss 0.4050
epoch 2/3 mean loss 0.2158
epoch 3/3 mean loss 0.1995
=== Calibration Evidence (in-sample calibration slice, 105 items; not held-out) ===
Metric                 Before         After          Delta
Accuracy               0.5333         0.9905         +0.4572
Loss                   1.9663         0.2122         -1.7541
ECE                    0.4279         0.0618         -0.3661
Brier (multi-class)    0.7486         0.0093         -0.7393
```

These calibration numbers are on pairs the training saw, so they only show that training worked. The held-out
results are below. A model trained again gives the same decisions on the supplied file, with scores within
0.0001. Laya's limit, 0.9043, was the cheapest on the validation entries, counting a wrong link as 5 duplicates
([how](models.md#how-layas-limit-was-chosen)).

**Every way to search, with every way to decide.** Limits chosen on valid. 250 test entries, and the 70 cases of
experiment 2:

| Search | Decides | Limit | Test: right | Test: wrong link | Test: missed | 70 cases: right | 70 cases: wrong link |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF | Splink, first data (before) | 0.5 | 128 | 83 | 39 | 33 | 35 |
| TF-IDF | Splink, balanced data | 0.74 | 187 | 11 | 52 | 57 | 10 |
| TF-IDF | Laya | 0.934 | 208 | 1 | 41 | 60 | 1 |
| TF-IDF | Splink, and Laya must agree | 0.173 | 216 | 5 | 29 | 67 | 0 |
| **LaBSE** | **Laya** | **0.904** | **225** | **3** | **22** | **63** | **1** |
| LaBSE | Splink, and Laya must agree | 0.173 | 226 | 8 | 16 | 68 | 0 |
| LaBSE | Splink, balanced data | 0.789 | 177 | 10 | 63 | 55 | 10 |

![Share of right decisions by level for four options. TF-IDF and Splink get 0% on another number and 22% on Portuguese; LaBSE and Laya get 100% and 72%](images/notebook/balanced-by-level.png)

**Is Laya memorising?** Share of wrong answers on the pairs at 0.5, by part. Memorising would show as few mistakes
in train and many in test.

| Level | Splink balanced: train / valid / test | Laya: train / valid / test |
| --- | --- | --- |
| Different 4: another word | 0.49 / 0.34 / 0.54 | 0.01 / 0.04 / 0.10 |
| Match 2: written another way | 0.09 / 0.06 / 0.04 | 0.00 / 0.02 / 0.08 |
| Match 3: in Portuguese | 0.71 / 0.78 / 0.78 | 0.00 / 0.04 / 0.04 |
| Other levels | 0.00 to 0.12 | 0.00 to 0.02 |

A little: Laya makes up to 10% mistakes in the test on "another word", against 1% in train. Splink makes the same
mistakes everywhere: it cannot tell which word changed, so more data does not fix it.

**Conclusion.** I chose LaBSE + Laya:

- **Better:** wrong links fell from 83 to 3, and missed products from 39 to 22. "Another number" went from 0% to 100%.
- **Worse:** Laya refuses some names written another way (39 of 50, against 50), which become duplicates. On the
  70 cases, 6 existing products became duplicates instead of 2, such as "PlayStation 5" against "PlayStation 5
  Console".
- **Still hard:** Portuguese, 36 of 50. The 3 wrong links left are all there, such as "Batedeira Planetária
  KitchenAid" (a stand mixer) linked to "Meat Grinder KitchenAid".
- **The close second,** LaBSE with Splink and a Laya check, is right once more but makes 8 wrong links instead of 3,
  and needs two models to decide.

Splink trained on the balanced data is saved in `artifacts/matcher_balanced.json`, only for this experiment. On the
supplied file it gives the same 268 links and 1 new product, so only the harder test can tell the options apart.

## When the limit cannot help: numbers written as words

"GoPro Hero Doze" ("twelve" in Portuguese) is the "GoPro Hero 12", but Laya gives it 0.058, so it becomes a
duplicate. No limit fixes this: "GoPro Hero Onze" ("eleven"), another product, gets a higher score, 0.066. The likely
cause is the training data, which has no number written as a Portuguese word. In English it works: "GoPro Hero
Twelve" gets 0.933. These are a few names I tried by hand, not a measurement.

## What did not work

| Tried | What happened |
| --- | --- |
| Laya as published | No better than guessing on Portuguese pairs (average precision 0.047) |
| Laya with its default training loss | Nearly every answer was 0 or 1, so no limit could separate good links from bad ones |
| Only adding hard pairs, without balancing | They got lost among 2,775 easy ones: wrong links went from 35 to 32 |
| Only balancing, without hard pairs | 35 to 32 as well |
| A minimum gap between the best two candidates | Prevented no error, so it was removed |
| e5-small or MiniLM instead of LaBSE | Found fewer products: 78% and 72%, against 94% |

The two quick checks on balancing are not in the repository.

## What this does not prove

- **The labels may be wrong.** One LLM gave them, and the 52-pair sheet for a person is empty.
- **One LLM did two jobs.** It judged the real pairs and wrote 500 of the rewrites, so the two are not independent.
- **The LLM had a hint.** Its prompt uses "Roteador" and "Router" as an example, one of the 2 hard real cases.
- **The real test is easy.** All 60 entries match by exact name.
- **The hard cases are my guess** of how sellers write. Claude wrote them for both training and testing.
- **The balanced test has the same amount of each level.** Real files are mostly easy, so 225 of 250 is not what a
  real file would give. It shows where each model fails.
- **Splink treats the fields as independent,** but brand and category are related, so its probabilities are rough.
- **The limits come from small groups:** 663 pairs for Splink, 250 entries for Laya.

What I would do about them is in [Next steps](next-steps.md).

## Files and how to run again

| File | What it is |
| --- | --- |
| `evaluation/consolidation.ipynb` | This notebook. Trains Splink, writes `artifacts/matcher.json` |
| `evaluation/balanced.py` | Builds the balanced data, trains Laya and scores experiment 3 |
| `evaluation/portuguese.py` | Experiments 1 and 2 |
| `evaluation/data/` | The pairs, the hard cases and the saved scores ([list](../evaluation/data/README.md)) |
| `artifacts/matcher.json` | Splink's weights and limits |
| `artifacts/laya.json` | Laya's model folder and limit |
| `artifacts/matcher_balanced.json` | Splink trained on the balanced data, only for experiment 3 |

Run the notebook again (about a minute, no API key; it rewrites `artifacts/matcher.json`):

```bash
uv sync --locked --extra evaluation
uv run --extra evaluation jupyter nbconvert --to notebook --execute --inplace evaluation/consolidation.ipynb
```

To train Laya again, see step 3 of the [setup](../README.md#setup) and [Train again](models.md#train-again).
