# Training and experiments

How the models were trained, what I tested, and why the importer moved from TF-IDF and Splink to LaBSE and Laya.

![The first version missed Portuguese names and linked similar new products wrongly. Harder data and new models fixed most of it](images/experiments-flow.svg)

**No label was checked by a person.** Labels come from an LLM or from how a pair was built, and Claude wrote the hard
pairs of both the training and the test. Real sellers may write differently.

## The data

The supplied files do not say which entry is which product, so I made labelled **pairs**: a seller entry, a catalog
product, and "same" or "different".

| Dataset | Pairs | What is in it | Used by |
| --- | ---: | --- | --- |
| First (`pairs.jsonl`) | 7,996 | Real entries, similar catalog products and rewritten names. Mostly easy | Splink |
| Balanced (`balanced_pairs.jsonl`) | 1,727 | Pairs of the first one, plus hard and Portuguese ones | Laya |

How the first one was made and labelled is in [evaluation.md](evaluation.md#how-the-training-data-was-made).

**The balanced one is a stratified sample.** I split the pairs into 7 levels of difficulty, from equal names to
"another number", and took the same number from each. Inside a level, the pairs written by hand come first and the
rest are drawn at random. A simple random sample would be almost all easy pairs, which is what went wrong the first
time.

## How Laya was trained

![Three sources of pairs go through a stratified sample into train, validation and test. Train teaches Laya, validation chooses the limit, test measures it](images/training-flow.svg)

- **Start:** the published multilingual Laya. Untrained, it was no better than guessing on Portuguese names.
- **Training:** 3 passes over 1,050 pairs, 450 "same" and 600 "different". The settings are in `train_laya`, in
  [`evaluation/portuguese.py`](../evaluation/portuguese.py).
- **One setting mattered most:** the training loss. With the default one, nearly every answer was 0 or 1, so no limit
  could separate sure links from doubtful ones.
- **The limit:** the cheapest on the validation entries ([details](models.md#how-layas-limit-was-chosen)).

The command is in the [setup](../README.md#setup), and how to train again is in [models.md](models.md#train-again).

## Experiment 1: Portuguese names

**What I tested.** The catalog is in English, but sellers may write in Portuguese. Does LaBSE help? Claude wrote
320 Portuguese names: 119 to choose limits and 201 to measure.

| On 201 names | TF-IDF + Splink (before) | The same, with LaBSE added |
| --- | ---: | ---: |
| Right product among the candidates | 62% | 94% |
| Correct links | 53 | 93 |
| Duplicates created | 93 | 41 |
| Sent to a person | 54 | 65 |
| Wrong links | 1 | 2 |

Here LaBSE also searches, and gives a second opinion when Splink does not link. Laya comes in experiment 3.

**Conclusion.** Search with LaBSE. Two smaller models, e5-small and MiniLM, found fewer products (78% and 72%).

## Experiment 2: new products that look like an old one

**What I tested.** Can the importer tell a new "iPhone 14 Pro" from the "iPhone 15 Pro" in the catalog? Claude
wrote 70 cases: 45 new products that look like an existing one, and 25 existing products written another way.

| Right answers | TF-IDF + Splink (before) | LaBSE + Laya (now) | |
| --- | ---: | ---: | --- |
| New products kept apart | 8 of 45 | 44 of 45 | Much better |
| Existing products recognized | 23 of 25 | 19 of 25 | A little worse |
| **Total** | **31 of 70** | **63 of 70** | **Better** |

- **What got better:** wrong links fell from 35 to 1. Splink gave "iPhone 14 Pro" a score of 0.9996 against
  "iPhone 15 Pro", so it was sure of a wrong answer.
- **What got worse:** Laya is more careful, so 6 existing products became duplicates instead of 2. One is
  "PlayStation 5", which the catalog calls "PlayStation 5 Console".

**Conclusion.** The change is worth it, because a wrong link is worse than a duplicate. Splink failed because
its training data was too easy: no pair differed just by the model number. That is why I made the harder data
of experiment 3, which is also where Laya was trained. The products of these 70 cases were not used in that
training.

## Experiment 3: harder, balanced data

**What I tested.** Do harder training data and other models fix the mistakes of experiments 1 and 2? I trained
Splink and Laya on the data above, and tested them on 250 entries whose products were not in the training.

| Right answers | Example: seller name / catalog name | TF-IDF + Splink (before) | LaBSE + Laya (now) | |
| --- | --- | ---: | ---: | --- |
| Same name | Car  Bluetooth Adapter / Car Bluetooth Adapter | 50 of 50 | 50 of 50 | Equal |
| Written another way | LG Front Load Washer / Washing Machine LG Front Load | 50 of 50 | 39 of 50 | Worse |
| In Portuguese | Pastilhas de Cloro para Piscina / Pool Chlorine Tablets | 11 of 50 | 36 of 50 | Better |
| New: another number | Olympic Barbell 6 Feet / Olympic Barbell 7 Feet | 0 of 50 | 50 of 50 | Much better |
| New: another word | Flower Vase Ceramic Set / Flower Vase Glass Set | 17 of 50 | 50 of 50 | Much better |
| **Total** | | **128 of 250** | **225 of 250** | **Better** |

- **What got better:** wrong links fell from 83 to 3, and missed products from 39 to 22.
- **What got worse:** Laya refuses some names written another way, which become duplicates.
- **What is still hard:** Portuguese. The 3 wrong links left are all there, such as "Batedeira Planetária
  KitchenAid" (a stand mixer) linked to "Meat Grinder KitchenAid".

**Was it the data or the model?** Both helped:

| Search + who decides | Right | Wrong links | Missed |
| --- | ---: | ---: | ---: |
| TF-IDF + Splink, old data | 128 | 83 | 39 |
| TF-IDF + Splink, new data | 187 | 11 | 52 |
| TF-IDF + Laya | 208 | 1 | 41 |
| **LaBSE + Laya** | **225** | **3** | **22** |
| LaBSE + Splink, old data, and Laya must agree | 226 | 8 | 16 |

With the new data Splink learns that a number matters, but it still cannot tell which word changed. Laya can.

**Conclusion.** I chose LaBSE + Laya. The last row is right once more, but makes 8 wrong links instead of 3, and
needs two models to decide. The gap between these two is small.

## When the limit cannot help: numbers written as words

"GoPro Hero Doze" ("twelve" in Portuguese) is the "GoPro Hero 12", but Laya gives it 0.058, so it becomes a
duplicate. No limit fixes this: "GoPro Hero Onze" ("eleven"), another product, gets a higher score, 0.066. The
likely cause is the training data, which has no number written as a Portuguese word. In English it works: "GoPro
Hero Twelve" gets 0.933. These are a few names I tried by hand, not a measurement.

## What did not work

| Tried | What happened |
| --- | --- |
| Laya as published | Almost random on Portuguese pairs |
| Laya with its default training loss | Nearly every answer was 0 or 1, so no threshold could separate good links from bad ones. I trained it again with another loss |
| Only adding hard pairs, without balancing | They got lost among 2,775 easy ones: wrong links went from 35 to 32 |
| Only balancing, without hard pairs | 35 to 32 as well |

The last two were quick checks; their script is not in the repository.

## How Splink was trained

Splink is the light option. It learned from 4,638 pairs of the first dataset, in the
[notebook](../evaluation/consolidation.ipynb). For each field it counts two things: how often a result happens when the
products are the same (**m**), and when they are different (**u**). The points are `log2(m / u)`:

| Field | Result | Points |
| --- | --- | ---: |
| Name, without numbers | equal | +13.03 |
| | almost equal (Jaro-Winkler 0.95 or more) | +8.51 |
| | similar (0.88 or more) | +1.36 |
| | a little similar (0.75 or more) | −2.34 |
| | different | −4.78 |
| Numbers | same / different | +4.20 / −5.94 |
| Brand | same / different | +3.96 / −13.19 |
| Category | same / different | +1.59 / −2.71 |

A missing field gives 0 points. The sum starts at −1.51, because only 26% of the training pairs are matches, and is
turned into a probability.

**Why Splink was chosen first.** On 663 validation pairs its average precision was 0.997, against 0.926 for name
similarity and 0.791 for exact names.

### Splink's limits

- **Link from 0.5.** The data allowed 0.373, but it has few hard pairs, so I raised it to be careful.
- **Create below 0.173.** This is the lowest score of a true match that Splink can recognize. In between, a person
  decides.

## Files

| File | What it is |
| --- | --- |
| `evaluation/consolidation.ipynb` | Trains Splink, and holds the full numbers and intervals. Sections 10 to 12 are the experiments |
| `evaluation/balanced.py` | Builds the balanced dataset, trains Laya and scores experiment 3 |
| `evaluation/portuguese.py` | Experiments 1 and 2 |
| `evaluation/data/` | The pairs, the hard cases and the saved answers of the models ([list](../evaluation/data/README.md)) |
| `artifacts/laya.json` | Laya's model folder and limit |
| `artifacts/matcher.json` | Splink's numbers and limits |
| `artifacts/matcher_balanced.json` | Splink trained on the balanced data, only for experiment 3 |
