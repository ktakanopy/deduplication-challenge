# Training and evaluation


- [How to read this page](#how-to-read-this-page)
- [1. The data](#1-the-data)
- [2. Training Splink](#2-training-splink)
- [3. How Laya was trained](#3-how-laya-was-trained)
- [4. How good is each score?](#4-how-good-is-each-score)
- [5. Choosing the limits](#5-choosing-the-limits)
- [6. Finding the candidates: TF-IDF against
  LaBSE](#6-finding-the-candidates-tf-idf-against-labse)
- [7. The whole decision, on the
  test](#7-the-whole-decision-on-the-test)
- [8. Where the default still fails](#8-where-the-default-still-fails)
- [9. The supplied file](#9-the-supplied-file)
- [10. What these numbers do not
  prove](#10-what-these-numbers-do-not-prove)
- [11. What this page writes](#11-what-this-page-writes)

<!--
This file is the source of docs/training.md. Do not edit that file by hand: change this one
and render it again from the repository root:
&#10;    uv run --extra evaluation quarto render evaluation/training.qmd --output-dir "$PWD/docs"
&#10;The code is hidden in the rendered page (echo: false), so the page reads as a report. Links are
written as seen from docs/, where the page is rendered.
-->

This page trains the light model, Splink, chooses the limits of both
models, and compares the two options of the importer on the same test:

- **The default, LaBSE + Laya.** LaBSE finds the 5 nearest catalog
  products by meaning, and Laya, a small model trained on our pairs,
  says how likely each one is the same product.
- **The light option, TF-IDF + Splink.** TF-IDF finds the 5 nearest
  products by shared letters, and Splink adds up points for the name,
  numbers, brand and category.

Every number and chart below is computed when this page is rendered,
from [`evaluation/training.qmd`](../evaluation/training.qmd). It also
writes `artifacts/matcher.json`, the file the importer reads for Splink.

> **Read the numbers with care.** No label was checked by a person: they
> come from an LLM or from how a pair was built. Claude wrote the hard
> cases for both training and test. Real sellers may write differently.

## How to read this page

**The words.** An *entry* is one product sent by a seller. A *candidate*
is a catalog product that may be the same. A *pair* is one entry next to
one candidate, labelled `same` or `different`. A *wrong link* puts a
seller under a product they do not sell: it is the worst mistake,
because nobody notices it. A *duplicate* creates a product the catalog
already had: it is cheaper, because it can be merged later.

**The metrics.**

| Metric | Question it answers |
|----|----|
| Recall@k | Is the right product among the first k candidates of the search? |
| Average precision (AP) | Over all pairs together, how well does the score put right pairs above wrong ones? 1 is perfect |
| Calibration | Does a score of 0.7 mean the pair is right 70% of the time? |
| Right, wrong link, duplicate | What happens to each whole entry, as in the importer |

**The brackets.** In `471 of 578 = 81.5% [78.4%, 84.8%]`, the brackets
are a 95% interval: where the value would likely fall on another sample
of the same kind. Every interval on this page comes from the same
method, the **bootstrap over entries**: the entries are drawn again at
random, with repeats, 1,000 times, the number is computed each time, and
the interval holds the middle 95% of the results. Whole entries are
drawn, because the pairs of one entry share its text and are not
independent. One limit of the method: a result of 0% or 100% gives an
interval of \[0%, 0%\] or \[100%, 100%\], because every draw gives the
same result. That does not mean certainty, only that the sample is too
small to show the doubt.

The intervals cover only the doubt that comes from having few examples,
not wrong labels or a different kind of seller.

## 1. The data

**Where the labels come from.** Nothing in the supplied files says which
entry is which product, so labelled pairs were made. Real entries and
catalog neighbours were labelled by an LLM (Claude Opus 5.5), which saw
only names, brands and categories, never a score. Rewrites of catalog
names (spaces, accents, word order, abbreviations, Portuguese) are
labelled by how they were made. Claude also wrote, by hand, hard pairs:
new products that differ from a catalog product by one number or one
word, difficult ways to write the same product, and Portuguese names.

| Source | How the label is known | File |
|----|----|----|
| Real entries and catalog neighbours | An LLM judged each pair | `pairs.jsonl` |
| Rewrites of catalog names | How they were made | `pairs.jsonl` |
| Hard pairs and Portuguese names, first set | Written by hand | `judge/hard_pairs.txt`, `judge/portuguese_extra.tsv` |
| Hard pairs and Portuguese names, second set | Written by hand | `judge/hard_pairs_more.txt`, `judge/portuguese_more.tsv` |
| Two catalog products of the same part | The catalog has no duplicates: always different | made by code (`catalog_pairs`) |
| A catalog name with extra spaces or another case | Equal after cleaning: the same product | made by code (`same_name_rewrites`) |

**The second set was written after the first results were known,** to
double the data. It was written from the catalog names only, without
looking at any model score, but its author knew which kinds of cases the
models found hard. It feeds train, valid and test alike, so it can make
the test look more like the training data than real sellers would.

The LLM was asked one question: *would a shopper who orders one accept
the other as exactly what they ordered?* The full prompt is
[`judge_prompt.md`](../evaluation/pairs/judge_prompt.md), and every
judged pair records the model and a reason. In short:

| Still the same product | A different product |
|----|----|
| Another language | Another model, version or number |
| Spaces, case, accents, quote marks | Another size, capacity or count |
| Another word order | Men and women, adult and youth |
| Another category label | Another brand, or another type of product |

The files are listed in
[`evaluation/data/`](../evaluation/data/README.md).

**A stratified sample.** A simple random sample of these pairs is almost
all easy pairs, and a model trained on it never learns the hard cases.
So the pairs are split into 7 levels of difficulty, and the same number
is taken from each level: 300 to train, 100 to choose the limits (valid)
and 100 to test. Inside a level, the hand-written pairs come first and
the rest are drawn at random. The split is by product: no catalog
product is in two parts, so the test never shows a product the models
learned from.

| level | train | valid | test | example |
|----|----|----|----|----|
| different 1: nothing similar | 300 | 100 | 100 | Xbox Series X / Tackle Box Organized |
| different 2: same brand or similar name | 300 | 100 | 71 | Samsung External SSD 2TB / Curved Monitor Samsung 27” |
| different 3: another number | 300 | 100 | 100 | portable monitor asus 13.3” / Portable Monitor ASUS 15.6” |
| different 4: another word | 300 | 100 | 100 | Soup Maker Philips / Pasta Maker Philips |
| match 1: same name | 300 | 100 | 100 | USB-C Cable Braided / USB-C Cable Braided |
| match 2: written another way | 299 | 100 | 100 | Dig. Piano Casio / Digital Piano Casio |
| match 3: in Portuguese | 300 | 100 | 100 | Embutideira de Linguiça / Sausage Stuffer |

A level that is a little short had not enough products for its full
share, such as “same brand or similar name” in test.

**From pairs to entries.** The importer does not see pairs. It sees an
entry, searches 5 candidates, and decides. So the limits are chosen, and
the options are compared, on whole **entries**. An entry has a known
right answer in 5 levels: the 3 “match” levels, where the right answer
is a catalog product, and “another number” and “another word”, where it
is a new product. Levels “different 1” and “different 2” are pairs of
two catalog products, not entries with an answer, so they are used only
to train and to measure pairs.

The test has two more groups of entries, which no model ever learned
from:

- **Look-alikes:** 70 cases written separately, in the importer’s own
  format: 25 new products that differ by a number (“iPhone 14 Pro” when
  the catalog has “iPhone 15 Pro”), 20 that differ by a word (“iPhone 15
  Pro Max”), and 25 catalog products written another way (“Celular
  iPhone 15 Pro”). Their products are in no part of the balanced data.
  Each one also counts in the level it belongs to.
- **More Portuguese names:** Portuguese names of test products that the
  balanced sample left out. Names of train or valid products are not
  used, because Laya learned from those products and the limits were
  chosen on them.

| part  | group      | entries |
|-------|------------|---------|
| test  | balanced   | 500     |
| test  | look-alike | 70      |
| test  | portuguese | 8       |
| valid | balanced   | 500     |

## 2. Training Splink

**What Splink learns.** For each field, Splink puts a pair into one
level (for the name: same words, very similar, similar, a little
similar, different) and learns two numbers per level: how often it
happens when the two products are the same (**m**), and when they are
different (**u**). The level’s weight is `log2(m / u)`: positive means
“probably the same”, negative “probably different”, and a missing field
weighs 0. To score a pair, the weights are added to a starting value and
the sum is turned into a probability.

**What it learns from.** The 2,099 training pairs, except the Portuguese
names that share no word with the English one. Those teach Splink that
two names can be completely different as long as brand and category
agree, which causes wrong links. Laya learns from all 2,099.

Splink learned from **1943 pairs** (743 same), after leaving out 156
Portuguese names that share no word. The starting probability is 0.382,
the share of same pairs.

| comparison | level                                  | m      | u      | weight |
|------------|----------------------------------------|--------|--------|--------|
| name       | Exact match on name                    | 0.5397 | 0.2508 | +1.11  |
| name       | Jaro-Winkler distance of name \>= 0.95 | 0.0794 | 0.0117 | +2.77  |
| name       | Jaro-Winkler distance of name \>= 0.88 | 0.1629 | 0.1117 | +0.54  |
| name       | Jaro-Winkler distance of name \>= 0.75 | 0.0794 | 0.2325 | -1.55  |
| name       | All other comparisons                  | 0.1386 | 0.3933 | -1.50  |
| numbers    | Exact match on numbers                 | 0.9545 | 0.0985 | +3.28  |
| numbers    | All other comparisons                  | 0.0455 | 0.9015 | -4.31  |
| brand      | Exact match on brand                   | 0.9999 | 0.5708 | +0.81  |
| brand      | All other comparisons                  | 0.0001 | 0.4292 | -12.07 |
| category   | Exact match on category                | 0.9710 | 0.6609 | +0.56  |
| category   | All other comparisons                  | 0.0290 | 0.3391 | -3.55  |

<img src="training_files/figure-commonmark/cell-6-output-1.png"
data-fig-alt="Bar chart of Splink&#39;s weight per level. Positive bars push towards the same product, negative ones towards different products" />

**Reading it.** The longest bars decide the most. A different brand is
close to a veto (-12.07), and different numbers weigh a lot (-4.31),
because the training data has pairs like “Thermos 20oz” and “Thermos
40oz”. The same words in the name are only weak proof (+1.11): the
training data also has many different products whose names share almost
every word, such as “Phone Case Samsung Galaxy Fold” and “Phone Case
Samsung Galaxy”. Splink sees that two names are alike, but not which
word changed, so it cannot tell those apart.

## 3. How Laya was trained

Laya is trained outside this page, because it needs a 680 MB model and
about a minute of GPU time. The command is step 3 of the
[setup](../README.md#setup), and the settings are in `train_laya`, in
[`evaluation/portuguese.py`](../evaluation/portuguese.py). It starts
from the published multilingual Laya, which was no better than guessing
on Portuguese pairs, and goes 3 times over the same 2,099 training pairs
(899 same). One setting mattered most: with Laya’s default training
loss, nearly every answer was 0 or 1, so no limit could separate sure
links from doubtful ones.

The output of the training, about 3 minutes on a MacBook with an M4 Pro
chip:

```text
training Laya on 2099 pairs (899 matches)
train items 1890, calibration items 209, eval items 209 (calibration_slice), skipped {}, device mps
optimizer budget: 1890 train item(s), effective batch up to 32 (micro_batch 16 x grad_accum 2), 180 optimizer updates over 3 epoch(s)
epoch 1/3 mean loss 0.3330
epoch 2/3 mean loss 0.2075
epoch 3/3 mean loss 0.2001
=== Calibration Evidence (in-sample calibration slice, 209 items; not held-out) ===
Metric                 Before         After          Delta
Accuracy               0.5359         0.9856         +0.4497
ECE                    0.4006         0.0640         -0.3366
```

The calibration lines are measured on pairs the training saw, so they
only show that training worked. This page reads Laya’s scores from
`evaluation/data/`, saved by `python -m evaluation.balanced score`, so
it renders in seconds without the model.

## 4. How good is each score?

Before any limit, a first question: does the score put right pairs above
wrong ones? This looks at **pairs**, all together, on the valid and test
parts, with the **average precision**: it follows the list of pairs from
the highest score down and measures how often the pairs at the top are
right. 1 is perfect.

It is shown twice. Over all pairs, and over the **hard levels** only:
another number, another word, written another way, and in Portuguese.
Three levels are easy (same name, nothing similar, same brand or similar
name): any score separates them, and they would hide the differences
between the models.

| part | score | all pairs | average precision, all \[bootstrap\] | hard pairs | average precision, hard levels \[bootstrap\] |
|----|----|----|----|----|----|
| valid | Splink | 700 | 0.854 \[0.811, 0.896\] | 400 | 0.776 \[0.716, 0.837\] |
| valid | Laya | 700 | 0.993 \[0.984, 0.998\] | 400 | 0.989 \[0.975, 0.997\] |
| test | Splink | 671 | 0.787 \[0.733, 0.840\] | 400 | 0.659 \[0.591, 0.726\] |
| test | Laya | 671 | 0.983 \[0.975, 0.990\] | 400 | 0.967 \[0.951, 0.980\] |

<img src="training_files/figure-commonmark/cell-10-output-1.png"
data-fig-alt="Precision against recall on the test pairs, for Splink and Laya, and their calibration curves" />

**Reading it.** On the left, the closer a curve stays to the top right,
the better: it links many right pairs before the first wrong ones. On
the right, a curve on the diagonal means the score can be read as a
probability; above it, the model is more careful than it says; below it,
more confident.

**A high average precision does not mean few mistakes.** It measures the
order of the scores, over every possible limit. The importer uses one
limit, and a right pair that scores 0.8 is well ordered, above almost
every wrong pair, but still below Laya’s limit of about 0.9: it becomes
a duplicate. The mistakes at the chosen limit are measured in section 5,
with precision and recall, and in section 7, entry by entry.

**Is Laya memorising?** If it were, it would make almost no mistakes on
the training pairs and many on the test pairs. The share of wrong
answers at 0.5, level by level:

| level | Splink: train | Splink: valid | Splink: test | Laya: train | Laya: valid | Laya: test |
|----|----|----|----|----|----|----|
| different 1: nothing similar | 1% | 0% | 0% | 0% | 1% | 0% |
| different 2: same brand or similar name | 4% | 0% | 0% | 0% | 0% | 0% |
| different 3: another number | 0% | 0% | 0% | 0% | 0% | 0% |
| different 4: another word | 41% | 41% | 53% | 0% | 9% | 15% |
| match 1: same name | 5% | 6% | 0% | 0% | 0% | 0% |
| match 2: written another way | 10% | 14% | 47% | 0% | 6% | 25% |
| match 3: in Portuguese | 74% | 78% | 76% | 1% | 4% | 7% |

## 5. Choosing the limits

A score becomes a decision through a limit: at or above it the entry is
linked, below it a new product is created. An equal name always links,
before any model. Both models get their limit from the same **cost
rule**, on the **valid** entries:

1.  Give each mistake a price: a **wrong link costs 5**, a **duplicate
    costs 1**.
2.  Try every possible limit, and count the mistakes it would make.
3.  The cost of a limit is `5 × wrong links + 1 × duplicates`. The
    cheapest limit wins.

The 5 is a choice, not a measurement: a wrong link is hard to notice,
while a duplicate can be merged later. A higher price would raise the
limit, giving fewer wrong links and more duplicates. Each model is
chosen with its own search, as the importer runs them: Laya with LaBSE,
Splink with TF-IDF.

**Why a cost, and not precision and recall?** They measure the same two
mistakes: a low precision means wrong links, and a low recall means
products that existed but were created again, the duplicates. But they
are two numbers, and a limit is one point, so any way to choose it hides
a weight between them:

| Way to choose | What it assumes |
|----|----|
| Precision of at least 99% | Only wrong links matter. The duplicates it creates are not counted at all |
| The highest F1 | A wrong link and a duplicate are equally bad, which is not true here |
| F-beta, with beta below 1 | Precision matters more, but “how much more” is hidden in a number that is hard to explain |
| The cost rule | One wrong link is as bad as 5 duplicates, said openly |

The cost rule is the same trade between precision and recall, with the
weight said in plain words: to change the priority, change the 5. It
also counts every entry the way the importer decides it, including new
products, where creating a product is the right answer; precision and
recall look only at links. The precision and recall at the chosen limits
are shown below anyway, for readers used to them.

**Laya, with LaBSE:** links from **0.9423**. The chosen limit and its
neighbours:

| limit  | wrong links | duplicates | cost             |
|--------|-------------|------------|------------------|
| 0.9421 | 10          | 44         | 5 × 10 + 44 = 94 |
| 0.9423 | 8           | 45         | 5 × 8 + 45 = 85  |
| 0.9424 | 8           | 46         | 5 × 8 + 46 = 86  |

**Splink, with TF-IDF:** links from **0.9156**.

| limit  | wrong links | duplicates | cost              |
|--------|-------------|------------|-------------------|
| 0.8975 | 3           | 162        | 5 × 3 + 162 = 177 |
| 0.9156 | 2           | 163        | 5 × 2 + 163 = 173 |
| 0.9499 | 2           | 173        | 5 × 2 + 173 = 183 |

<img src="training_files/figure-commonmark/cell-13-output-1.png"
data-fig-alt="Histograms of Laya and Splink scores on the valid pairs, same pairs and different pairs, with the limits marked" />

**Reading it.** The fewer bars of one colour on the wrong side of a
limit, the better the score. Laya’s same pairs pile up near 1 and its
different pairs near 0, with little in between. Splink’s mix more in the
middle, so any limit leaves more of them on the wrong side.

**Precision and recall at the chosen limits,** on whole entries.
Precision: of the entries linked, how many went to the right product.
Recall: of the entries whose product is in the catalog, how many were
linked to it.

| model | part | precision \[bootstrap\] | recall \[bootstrap\] |
|----|----|----|----|
| Laya, with LaBSE | valid | 248 of 256 = 96.9% \[94.5%, 98.8%\] | 248 of 300 = 82.7% \[78.0%, 86.7%\] |
| Laya, with LaBSE | test | 227 of 233 = 97.4% \[95.3%, 99.1%\] | 227 of 333 = 68.2% \[63.1%, 73.6%\] |
| Splink, with TF-IDF | valid | 137 of 139 = 98.6% \[96.4%, 100.0%\] | 137 of 300 = 45.7% \[40.3%, 51.7%\] |
| Splink, with TF-IDF | test | 139 of 161 = 86.3% \[80.7%, 91.3%\] | 139 of 333 = 41.7% \[36.6%, 46.5%\] |

## 6. Finding the candidates: TF-IDF against LaBSE

The search does not decide anything. It only has to put the right
product among the candidates, because what it misses, no model can find
later. Neither search is trained: TF-IDF weighs pieces of 3 letters by
how rare they are in the catalog, and LaBSE is used as published.

**Recall@k on the test entries whose right answer is a catalog
product,** with a bootstrap interval at 5, the number the importer
reads:

| test entries | entries | TF-IDF @1 | TF-IDF @5 \[bootstrap\] | TF-IDF @10 | LaBSE @1 | LaBSE @5 \[bootstrap\] | LaBSE @10 |
|----|----|----|----|----|----|----|----|
| same name | 100 | 100% | 100 of 100 = 100.0% \[100.0%, 100.0%\] | 100% | 100% | 100 of 100 = 100.0% \[100.0%, 100.0%\] | 100% |
| written another way | 125 | 96% | 124 of 125 = 99.2% \[97.6%, 100.0%\] | 100% | 98% | 124 of 125 = 99.2% \[97.6%, 100.0%\] | 99% |
| in Portuguese | 108 | 45% | 60 of 108 = 55.6% \[47.2%, 64.8%\] | 60% | 79% | 100 of 108 = 92.6% \[87.0%, 97.2%\] | 94% |
| look-alikes, same product | 25 | 92% | 24 of 25 = 96.0% \[88.0%, 100.0%\] | 100% | 100% | 25 of 25 = 100.0% \[100.0%, 100.0%\] | 100% |
| more Portuguese names | 8 | 62% | 6 of 8 = 75.0% \[37.5%, 100.0%\] | 75% | 88% | 7 of 8 = 87.5% \[62.5%, 100.0%\] | 88% |
| all | 333 | 81% | 284 of 333 = 85.3% \[81.4%, 89.2%\] | 87% | 92% | 324 of 333 = 97.3% \[95.5%, 98.8%\] | 98% |

**Reading it.** Both find almost every name written in English. The
difference is Portuguese: LaBSE finds names by meaning, so “Pastilhas de
Cloro para Piscina” finds “Pool Chlorine Tablets”, while TF-IDF looks
for shared letters. Reading 10 candidates instead of 5 would find a few
more, at the cost of Laya reading twice as many.

How long each search takes per entry, measured separately on the same
computer (average of 20 Portuguese names; the larger catalog is the same
one repeated 10 times):

| Step           | 975 products | 9,750 products |
|----------------|-------------:|---------------:|
| Find, LaBSE    |        22 ms |         178 ms |
| Find, TF-IDF   |         4 ms |          34 ms |
| Decide, Laya   |        34 ms |          43 ms |
| Decide, Splink |       0.1 ms |         0.1 ms |

## 7. The whole decision, on the test

Now each search with each model, end to end, as the importer would
decide. Each of the 4 options gets its own limit, chosen on valid with
the cost rule of section 5.

| option | link from | right \[bootstrap\] | wrong links | duplicates |
|----|----|----|----|----|
| TF-IDF + Splink | 0.9156 | 362 of 578 = 62.6% \[58.7%, 66.3%\] | 22 | 194 |
| TF-IDF + Laya | 0.9427 | 442 of 578 = 76.5% \[72.8%, 79.8%\] | 2 | 134 |
| LaBSE + Splink | 0.9156 | 362 of 578 = 62.6% \[58.7%, 66.3%\] | 22 | 194 |
| LaBSE + Laya | 0.9423 | 471 of 578 = 81.5% \[78.4%, 84.8%\] | 6 | 101 |

**By group.** The balanced entries have the same number of each level;
the look-alikes and the extra Portuguese names were written separately.
Right answers, and in brackets the wrong links:

| option          | balanced        | look-alike   | portuguese |
|-----------------|-----------------|--------------|------------|
| TF-IDF + Splink | 313 of 500 (14) | 49 of 70 (8) | 0 of 8 (0) |
| TF-IDF + Laya   | 375 of 500 (1)  | 62 of 70 (1) | 5 of 8 (0) |
| LaBSE + Splink  | 313 of 500 (14) | 49 of 70 (8) | 0 of 8 (0) |
| LaBSE + Laya    | 402 of 500 (5)  | 63 of 70 (1) | 6 of 8 (0) |

**Is the difference real?** The difference in right answers between the
default and the light option, on the same test entries, with a bootstrap
interval:

LaBSE + Laya minus TF-IDF + Splink: **+18.9%** of the test entries
\[bootstrap +15.6%, +22.5%\]. The whole interval is above zero, so the
default is better on this test.

**By level,** the share of right answers on all test entries:

<img src="training_files/figure-commonmark/cell-20-output-1.png"
data-fig-alt="Share of right answers by level for the four options" />

**Who made each mistake?** A mistake on an entry whose product is in the
catalog comes either from the search, which did not bring the right
product among its 5 candidates, or from the model, which refused it or
chose another. A wrong link on a new product always comes from the
model.

| option | mistakes | the search missed the product | the model decided wrongly |
|----|----|----|----|
| TF-IDF + Splink | 216 | 49 | 167 |
| TF-IDF + Laya | 136 | 49 | 87 |
| LaBSE + Splink | 216 | 9 | 207 |
| LaBSE + Laya | 107 | 9 | 98 |

## 8. Where the default still fails

The wrong links and duplicates of LaBSE + Laya on the test, entry by
entry:

| outcome | group | level | entry_name | right_product | best_candidate | score |
|----|----|----|----|----|----|----|
| duplicate | balanced | in Portuguese | Pen Drive USB 128GB | USB Flash Drive 128GB | USB Flash Drive 128GB | 0.065 |
| duplicate | balanced | in Portuguese | Iluminador Circular Ring Light 18 Polegadas | Ring Light 18 inch | Ring Light 18 inch | 0.912 |
| duplicate | balanced | in Portuguese | Batedeira Planetária KitchenAid | Stand Mixer KitchenAid | Stand Mixer KitchenAid | 0.941 |
| duplicate | balanced | in Portuguese | Micro-ondas Panasonic Inverter | Microwave Panasonic Inverter | Microwave Panasonic Inverter | 0.840 |
| duplicate | balanced | in Portuguese | Panela Wok Elétrica | Electric Wok | Electric Wok | 0.941 |
| duplicate | balanced | in Portuguese | Jarra com Filtro de Água Brita | Water Filter Pitcher Brita | Water Filter Pitcher Brita | 0.932 |
| duplicate | balanced | in Portuguese | Notebook ASUS ZenBook 14 | Laptop ASUS ZenBook 14 | Notebook Dell Inspiron | 0.068 |
| duplicate | balanced | in Portuguese | Notebook Gamer MSI Raider | Gaming Laptop MSI Raider | Gaming Laptop MSI Raider | 0.070 |
| duplicate | balanced | in Portuguese | Esteira Ergométrica Dobrável | Treadmill Folding | Baby Carrier Ergonomic | 0.067 |
| duplicate | balanced | in Portuguese | Detector de Fumaça Inteligente Nest | Smart Smoke Detector Nest | Smart Smoke Detector Nest | 0.942 |
| duplicate | balanced | in Portuguese | Arranhador para Gatos com Vários Andares | Cat Tree Multi-Level | Cat Tree Multi-Level | 0.940 |
| duplicate | balanced | in Portuguese | Máquina de Ruído Branco | White Noise Machine | White Noise Machine | 0.940 |
| duplicate | balanced | in Portuguese | Aspirador de Pó Automotivo | Car Vacuum Cleaner | Car Vacuum Cleaner | 0.941 |
| duplicate | balanced | in Portuguese | Tênis de Basquete Jordan Retro | Basketball Shoes Jordan Retro | Basketball Shoes Jordan Retro | 0.942 |
| duplicate | balanced | in Portuguese | Tênis Casual Vans | Casual Sneakers Vans | Casual Sneakers Vans | 0.938 |
| duplicate | balanced | in Portuguese | Regata Esportiva | Tank Top Athletic | Mouth Guard Sports | 0.091 |
| duplicate | balanced | in Portuguese | Camiseta de Compressão | Compression Shirt | Sweatshirt Crewneck | 0.942 |
| duplicate | balanced | in Portuguese | Travesseiro Triangular Antirrefluxo | Bed Wedge Pillow | Mattress Protector Waterproof | 0.931 |
| duplicate | balanced | in Portuguese | Ferro a Vapor Rowenta | Steam Iron Rowenta | Steam Iron Rowenta | 0.915 |
| duplicate | balanced | in Portuguese | Espelho de Chão Corpo Inteiro | Mirror Full Length Floor | Body Pillow Full Length | 0.094 |
| duplicate | balanced | in Portuguese | Lixeira com Pedal | Trash Can Step Pedal | Trash Can Step Pedal | 0.146 |
| duplicate | balanced | in Portuguese | Lixeira de Compostagem para Bancada de Cozinha | Compost Bin Kitchen Counter | Bakeware Organizer Rack | 0.941 |
| duplicate | balanced | in Portuguese | Kit de Quadros com Moldura | Framed Prints Set | Framed Prints Set | 0.930 |
| duplicate | balanced | in Portuguese | Puff Gigante Adulto | Bean Bag Chair Adult | Bean Bag Chair Adult | 0.265 |
| duplicate | balanced | in Portuguese | Estante de Cozinha 4 Prateleiras | Bakers Rack 4-Tier | Dining Chairs Set of 4 | 0.936 |
| duplicate | balanced | in Portuguese | Açucareiro com Bico Dosador | Sugar Dispenser Pour Spout | Sugar Dispenser Pour Spout | 0.941 |
| duplicate | balanced | in Portuguese | Panos de Prato Kit com 8 | Kitchen Towels Set of 8 | Kitchen Towels Set of 8 | 0.801 |
| duplicate | balanced | in Portuguese | Kit Vassoura e Pá de Lixo | Broom and Dustpan Set | Mop and Bucket Set | 0.936 |
| duplicate | balanced | in Portuguese | Aparador de Grama com Fio de Nylon | Grass Trimmer String | Leaf Blower Cordless | 0.091 |
| duplicate | balanced | in Portuguese | Lavadora de Alta Pressão Elétrica | Pressure Washer Electric | Pressure Washer Electric | 0.928 |
| duplicate | balanced | in Portuguese | Tabela de Basquete Portátil | Basketball Hoop Portable | Table Tennis Net Portable | 0.875 |
| duplicate | balanced | in Portuguese | Rolamentos para Skate ABEC 9 | Skateboard Bearings ABEC 9 | Skateboard Bearings ABEC 9 | 0.919 |
| duplicate | balanced | in Portuguese | Kit Apoios para Flexão | Push-Up Bars Set | Resistance Bands Set | 0.855 |
| duplicate | balanced | in Portuguese | Anilhas de Ferro Fundido | Weight Plates Cast Iron | Weight Plates Cast Iron | 0.924 |
| duplicate | balanced | in Portuguese | Colar Cervical | Neck Brace Cervical Collar | Neck Brace Cervical Collar | 0.926 |
| duplicate | portuguese | in Portuguese | Fita de LED Philips Hue | LED Strip Lights Philips Hue | LED Strip Lights Philips Hue | 0.934 |
| duplicate | portuguese | in Portuguese | Gaiola de Agachamento | Squat Rack Power Cage | Punching Bag Stand | 0.549 |
| duplicate | balanced | written another way | ASUS ROG Mainboard for PC Gaming | Motherboard ASUS ROG | Motherboard ASUS ROG | 0.928 |
| duplicate | balanced | written another way | Blue Yeti USB Mic for Podcast & Streaming | Microphone Blue Yeti | Microphone Blue Yeti | 0.769 |
| duplicate | balanced | written another way | Manfrotto Pro Camera Tripod | Tripod Manfrotto Professional | Tripod Manfrotto Professional | 0.629 |
| duplicate | balanced | written another way | Philips Hue Smart LED Lightstrip | LED Strip Lights Philips Hue | LED Strip Lights Philips Hue | 0.940 |
| duplicate | balanced | written another way | Levoit Air Humidifier for Bedroom & Home | Humidifier Levoit | Humidifier Levoit | 0.910 |
| duplicate | balanced | written another way | LG Front Load Washer | Washing Machine LG Front Load | Washing Machine LG Front Load | 0.932 |
| duplicate | balanced | written another way | Panasonic Inverter Microwave Oven | Microwave Panasonic Inverter | Microwave Panasonic Inverter | 0.065 |
| duplicate | balanced | written another way | Igloo Portable Countertop Ice Machine | Ice Maker Countertop | Microwave Cart Stand | 0.084 |
| duplicate | balanced | written another way | Wok Pan Electric for Home Kitchen | Electric Wok | Electric Wok | 0.368 |
| duplicate | balanced | written another way | Crepe Maker Machine for Home | Crepe Maker | Crepe Maker | 0.932 |
| duplicate | balanced | written another way | Cuisinart Ice Cream Machine for Home | Ice Cream Maker Cuisinart | Ice Cream Maker Cuisinart | 0.878 |
| duplicate | balanced | written another way | Kitchen Cooking Timer, Digital | Timer Digital Kitchen | Timer Digital Kitchen | 0.757 |
| duplicate | balanced | written another way | Brita Water Pitcher with Filter | Water Filter Pitcher Brita | Water Filter Pitcher Brita | 0.926 |
| duplicate | balanced | written another way | MSI Raider Gaming Notebook | Gaming Laptop MSI Raider | Gaming Laptop MSI Raider | 0.064 |
| duplicate | balanced | written another way | SteelSeries Extended Gaming Mouse Mat RGB | Mousepad Extended RGB | Mousepad Extended RGB | 0.495 |
| duplicate | balanced | written another way | Roland Electronic Drum Kit | Drum Set Electronic Roland | Drum Set Electronic Roland | 0.071 |
| duplicate | balanced | written another way | Roku Ultra Streaming Player | Streaming Device Roku Ultra | Streaming Device Roku Ultra | 0.121 |
| duplicate | balanced | written another way | Logitech Harmony Remote Control Universal | Universal Remote Logitech Harmony | Universal Remote Logitech Harmony | 0.346 |
| duplicate | balanced | written another way | 200 Piece Tool Kit Set | Tool Set 200-Piece | Tool Set 200-Piece | 0.922 |
| duplicate | balanced | written another way | Coleman Camp Stove, Portable Outdoor Cooking | Camping Stove Portable | Camping Stove Portable | 0.755 |
| duplicate | balanced | written another way | Google Nest Smart Smoke Alarm | Smart Smoke Detector Nest | Smart Smoke Detector Nest | 0.060 |
| duplicate | balanced | written another way | Motorized Smart Blinds for Windows | Window Blinds Smart | Window Blinds Smart | 0.894 |
| duplicate | balanced | written another way | Furbo Treat Tossing Pet Camera | Pet Camera with Treat Dispenser | Pet Camera with Treat Dispenser | 0.907 |
| duplicate | balanced | written another way | Go Pet Club Cat Tower Multi Level | Cat Tree Multi-Level | Cat Tree Multi-Level | 0.060 |
| duplicate | balanced | written another way | 40 Gal Reptile Terrarium Tank | Reptile Terrarium 40 Gallon | Reptile Terrarium 40 Gallon | 0.923 |
| duplicate | balanced | written another way | Zoo Med Reptile Heat Lamp for Terrarium | Heat Lamp Reptile | Heat Lamp Reptile | 0.941 |
| duplicate | balanced | written another way | Graco Baby Pushchair Convertible | Baby Stroller Convertible | Baby Stroller Convertible | 0.059 |
| duplicate | balanced | written another way | Bololo UV Light Sanitizer for Baby | Sterilizer UV Light | Sterilizer UV Light | 0.667 |
| duplicate | balanced | written another way | Hatch Sound Machine White Noise for Sleep | White Noise Machine | White Noise Machine | 0.104 |
| duplicate | balanced | written another way | PowerPress T-Shirt Heat Press | Heat Press Machine | Heat Press Machine | 0.089 |
| duplicate | balanced | written another way | Fujitsu Document Scanner for Office | Scanner Document Fujitsu | Scanner Document Fujitsu | 0.942 |
| duplicate | balanced | written another way | Huion Drawing Tablet with Screen | Pen Display Huion | Pen Display Huion | 0.088 |
| duplicate | balanced | written another way | Belkin Wireless Charging Stand for Phone | Wireless Charger Stand | Wireless Charger Stand | 0.937 |
| duplicate | balanced | written another way | DJI Gimbal Stabilizer for Smartphone | Phone Gimbal Stabilizer | Phone Gimbal Stabilizer | 0.690 |
| duplicate | balanced | written another way | Insta360 Sports Action Cam | Action Camera Insta360 | Action Camera Insta360 | 0.116 |
| duplicate | balanced | written another way | ThisWorx Portable Car Vacuum | Car Vacuum Cleaner | Car Vacuum Cleaner | 0.224 |
| duplicate | balanced | written another way | EcoNour Car Windshield Sunshade | Sun Shade Windshield | Sun Shade Windshield | 0.739 |
| duplicate | balanced | written another way | Auto-Vox Wireless Rear View Camera | Backup Camera Wireless | Backup Camera Wireless | 0.064 |
| duplicate | balanced | written another way | Jordan Retro Basketball Sneakers | Basketball Shoes Jordan Retro | Tennis Shoes Wilson | 0.069 |
| duplicate | balanced | written another way | Teva Hurricane Sport Sandal | Sandals Teva Hurricane | Sandals Teva Hurricane | 0.305 |
| duplicate | balanced | written another way | Clarks Oxford Formal Shoes | Dress Shoes Oxford | Tennis Shoes Wilson | 0.065 |
| duplicate | balanced | written another way | Travelpro Spinner Carry On Suitcase | Carry-On Luggage Spinner | Tripod Travel Lightweight | 0.057 |
| duplicate | balanced | written another way | Slim Money Clip for Cash | Money Clip Slim | Money Clip Slim | 0.913 |
| duplicate | balanced | written another way | Brooks Brothers Oxford Cloth Button Down Dress Shirt | Button-Down Shirt Oxford | Button-Down Shirt Oxford | 0.085 |
| duplicate | balanced | written another way | Under Armour Sleeveless Athletic Tank Top | Tank Top Athletic | Tank Top Athletic | 0.831 |
| duplicate | balanced | written another way | Nike Compression Base Layer Top | Compression Shirt | Fleece Jacket North Face | 0.068 |
| duplicate | balanced | written another way | Lounge Pajama Shorts for Sleeping | Sleep Shorts Lounge | Sleep Shorts Lounge | 0.901 |
| duplicate | balanced | written another way | Rowenta Clothes Iron with Steam | Steam Iron Rowenta | Steam Iron Rowenta | 0.075 |
| duplicate | balanced | written another way | Neutype Full Body Floor Standing Mirror | Mirror Full Length Floor | Mirror Full Length Floor | 0.293 |
| duplicate | balanced | written another way | 13 Gal Touchless Trash Can | Trash Can Touchless 13 Gallon | Trash Can Touchless 13 Gallon | 0.936 |
| duplicate | balanced | written another way | simplehuman Pedal Step Garbage Can | Trash Can Step Pedal | Trash Can Step Pedal | 0.921 |
| duplicate | balanced | written another way | Home Hero Silicone Cooking Utensil Set | Kitchen Utensil Set Silicone | Kitchen Utensil Set Silicone | 0.753 |
| duplicate | balanced | written another way | Wilton Round Baking Pan Set for Cakes | Cake Pan Set Round | Cake Pan Set Round | 0.908 |
| duplicate | balanced | written another way | Marble Rolling Pin for Baking | Rolling Pin Marble | Rolling Pin Marble | 0.775 |
| duplicate | balanced | written another way | Americanflat Set of Framed Wall Art Prints | Framed Prints Set | Framed Prints Set | 0.932 |
| duplicate | balanced | written another way | Indoor Chaise Lounge Chair for Living Room | Chaise Lounge Indoor | Chaise Lounge Indoor | 0.527 |
| duplicate | balanced | written another way | mDesign Pantry Storage Organizer Bins | Pantry Organizer Bins | Pantry Organizer Bins | 0.681 |
| duplicate | balanced | written another way | 8 Kitchen Towels Set | Kitchen Towels Set of 8 | Kitchen Towels Set of 8 | 0.875 |
| duplicate | look-alike | written another way | iPhone 15 Pro Smartphone | iPhone 15 Pro | iPhone 15 Pro | 0.903 |
| duplicate | look-alike | written another way | Celular iPhone 15 Pro | iPhone 15 Pro | iPhone 15 Pro | 0.912 |
| duplicate | look-alike | written another way | Fone de Ouvido Sony WH-1000XM5 | Headphones Sony WH-1000XM5 | Headphones Sony WH-1000XM5 | 0.940 |
| duplicate | look-alike | written another way | PlayStation 5 | PlayStation 5 Console | PlayStation 5 Console | 0.858 |
| duplicate | look-alike | written another way | Apple Watch Series 9 | Smartwatch Apple Watch Series 9 | Smartwatch Apple Watch Series 9 | 0.477 |
| duplicate | look-alike | written another way | Caixa de Som Bluetooth JBL Flip 6 | Bluetooth Speaker JBL Flip 6 | Bluetooth Speaker JBL Flip 6 | 0.933 |
| wrong link | look-alike | another word | Cama Ortopédica para Cachorro Pequena | (a new product) | Orthopedic Dog Bed Large | 0.949 |
| wrong link | balanced | in Portuguese | Banco de Musculação Ajustável | Weight Bench Adjustable | Dumbbells Adjustable Pair | 0.950 |
| wrong link | balanced | in Portuguese | Prateleira de Canto 5 Níveis | Corner Shelf 5-Tier | Bookshelf 5-Shelf | 0.951 |
| wrong link | balanced | in Portuguese | Caixa Estanque para Câmera | Underwater Camera Housing | Camera Bag Shoulder | 0.945 |
| wrong link | balanced | in Portuguese | Caneleira de Futebol | Soccer Shin Guards | Shoulder Pads Football | 0.948 |
| wrong link | balanced | in Portuguese | Escada de Agilidade para Treino de Velocidade | Agility Ladder Speed Training | Hurdles Training Set | 0.954 |

**Reading it.** The wrong links are new products that differ from a
catalog product by one word, and Portuguese names linked to another
product of the same brand or room. Most duplicates are names written
very differently from the catalog, which Laya refuses: the cheaper
mistake, by design.

## 9. The supplied file

The real importer, with the Splink trained here and its limits, on a
copy of the catalog and the supplied file. It runs twice: the second run
must write nothing.

| status         | run 1 | run 2 |
|----------------|-------|-------|
| ALREADY_LINKED | 1     | 269   |
| CREATED        | 1     | 0     |
| LINKED         | 267   | 0     |

Against the expected answers: 268 right links and 1 right new product.
After each run the catalog has 976 products and 268 seller links.

Both options give the same result on this file, because 266 of its 269
entries match by name before any model. Only the harder test above can
tell them apart.

## 10. What these numbers do not prove

- **The labels may be wrong.** One LLM gave them, and no person has
  checked them. A 52-pair sheet for a person is ready in
  `evaluation/data/audit.csv`, still empty.
- **Claude wrote the hard cases for both training and test.** Real
  sellers may write differently, and a model can learn the style of
  whoever wrote its data.
- **The balanced test has the same number of each level.** Real files
  are mostly easy, so these shares are not what a real file would give.
  They show where each option fails.
- **The limits come from 500 valid entries,** and the cost of 5 per
  wrong link is a choice.
- **Splink treats the fields as independent,** but brand and category
  are related, so its probabilities are rough.
- **Numbers written as words are missed** by both options (next
  section).

What I would do about them is in [Next steps](next-steps.md).

### When the limit cannot help: numbers written as words

“GoPro Hero Doze” (“twelve” in Portuguese) is the “GoPro Hero 12”, but
Laya gives it 0.055, so it becomes a duplicate. No limit fixes this:
“GoPro Hero Onze” (“eleven”), another product, gets a higher score,
0.056. The likely cause is the training data, which has no number
written as a Portuguese word. In English it works: “GoPro Hero Twelve”
gets 0.958. These are a few names tried by hand, not a measurement.

## 11. What this page writes

`artifacts/matcher.json` holds Splink’s weights and limits, and a few
reference pairs with their scores, which a test uses to check that the
importer computes the same probabilities. Laya’s limit is written to
`artifacts/laya.json`.

Wrote `artifacts/matcher.json` (Splink links from 0.9156) and
`artifacts/laya.json` (Laya links from 0.9423).

To render this page again, from the repository root:

``` bash
uv run --extra evaluation quarto render evaluation/training.qmd --output-dir "$PWD/docs"
```

To compute the saved candidates and Laya’s scores again (this needs both
models, see the [setup](../README.md#setup)):

``` bash
uv run --extra evaluation --extra language python -m evaluation.balanced score
```
