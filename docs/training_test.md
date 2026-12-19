# Training and test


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
This file is the source of docs/training_test.md. Do not edit that file by hand: change this one
and render it again from the repository root:
&#10;    uv run --extra evaluation quarto render evaluation/training_test.qmd --output-dir "$PWD/docs"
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
from [`evaluation/training_test.qmd`](../evaluation/training_test.qmd).
It also writes `artifacts/matcher.json`, the file the importer reads for
Splink.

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
| AUC | The chance that a right pair scores above a wrong one. 0.5 is guessing |
| Calibration | Does a score of 0.7 mean the pair is right 70% of the time? |
| Right, wrong link, duplicate | What happens to each whole entry, as in the importer |

**The brackets.** In `225 of 250 = 90.0% [86.4%, 93.6%]`, the brackets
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
word, and difficult ways to write the same product.

**A stratified sample.** A simple random sample of these pairs is almost
all easy pairs, and a model trained on it never learns the hard cases.
So the pairs are split into 7 levels of difficulty, and the same number
is taken from each level: 150 to train, 50 to choose the limits (valid)
and 50 to test. Inside a level, the hand-written pairs come first and
the rest are drawn at random. The split is by product: no catalog
product is in two parts, so the test never shows a product the models
learned from.

| level | train | valid | test | example |
|----|----|----|----|----|
| different 1: nothing similar | 150 | 50 | 50 | Wrls Earbuds AirPods Pro / Wireless Charger Pad |
| different 2: same brand or similar name | 150 | 50 | 27 | Tie Silk Striped / Selfie Stick Tripod |
| different 3: another number | 150 | 50 | 50 | Stainless Steel 20oz Thermos / Thermos Stainless Steel 40oz |
| different 4: another word | 150 | 50 | 50 | Phone Case Samsung Galaxy Fold / Phone Case Samsung Galaxy |
| match 1: same name | 150 | 50 | 50 | Car Bluetooth Adapter / Car Bluetooth Adapter |
| match 2: written another way | 150 | 50 | 50 | All-Weather Floor Mats WeatherTech / Floor Mats All-Weather |
| match 3: in Portuguese | 150 | 50 | 50 | Tênis de Corrida em Trilha Salomon / Trail Running Shoes Salomon |

Only one level is short: there were not enough products for 50 test
pairs of “same brand or similar name”.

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
| test  | balanced   | 250     |
| test  | look-alike | 70      |
| test  | portuguese | 58      |
| valid | balanced   | 250     |

## 2. Training Splink

**What Splink learns.** For each field, Splink puts a pair into one
level (for the name: same words, very similar, similar, a little
similar, different) and learns two numbers per level: how often it
happens when the two products are the same (**m**), and when they are
different (**u**). The level’s weight is `log2(m / u)`: positive means
“probably the same”, negative “probably different”, and a missing field
weighs 0. To score a pair, the weights are added to a starting value and
the sum is turned into a probability.

**What it learns from.** The 1,050 training pairs, except the Portuguese
names that share no word with the English one. Those teach Splink that
two names can be completely different as long as brand and category
agree, which causes wrong links. Laya learns from all 1,050.

Splink learned from **964 pairs** (364 same), after leaving out 86
Portuguese names that share no word. The starting probability is 0.378,
the share of same pairs.

| comparison | level                                  | m      | u      | weight |
|------------|----------------------------------------|--------|--------|--------|
| name       | Exact match on name                    | 0.5192 | 0.2500 | +1.05  |
| name       | Jaro-Winkler distance of name \>= 0.95 | 0.0852 | 0.0117 | +2.87  |
| name       | Jaro-Winkler distance of name \>= 0.88 | 0.1786 | 0.1283 | +0.48  |
| name       | Jaro-Winkler distance of name \>= 0.75 | 0.0687 | 0.2283 | -1.73  |
| name       | All other comparisons                  | 0.1484 | 0.3817 | -1.36  |
| numbers    | Exact match on numbers                 | 0.9652 | 0.1067 | +3.18  |
| numbers    | All other comparisons                  | 0.0348 | 0.8933 | -4.68  |
| brand      | Exact match on brand                   | 0.9999 | 0.5973 | +0.74  |
| brand      | All other comparisons                  | 0.0001 | 0.4027 | -11.98 |
| category   | Exact match on category                | 0.9520 | 0.7040 | +0.44  |
| category   | All other comparisons                  | 0.0480 | 0.2960 | -2.62  |

<img src="training_test_files/figure-commonmark/cell-6-output-1.png"
data-fig-alt="Bar chart of Splink&#39;s weight per level. Positive bars push towards the same product, negative ones towards different products" />

**Reading it.** The longest bars decide the most. A different brand is
close to a veto (-11.98), and different numbers weigh a lot (-4.68),
because the training data has pairs like “Thermos 20oz” and “Thermos
40oz”. The same words in the name are only weak proof (+1.05): the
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
on Portuguese pairs, and goes 3 times over the same 1,050 training
pairs. One setting mattered most: with Laya’s default training loss,
nearly every answer was 0 or 1, so no limit could separate sure links
from doubtful ones.

The output of a fresh training, on a MacBook with an M4 Pro chip:

```text
training Laya on 1050 pairs (450 matches)
train items 945, calibration items 105, eval items 105 (calibration_slice), skipped {}, device mps
epoch 1/3 mean loss 0.4050
epoch 2/3 mean loss 0.2158
epoch 3/3 mean loss 0.1995
=== Calibration Evidence (in-sample calibration slice, 105 items; not held-out) ===
Metric                 Before         After          Delta
Accuracy               0.5333         0.9905         +0.4572
ECE                    0.4279         0.0618         -0.3661
```

The calibration lines are measured on pairs the training saw, so they
only show that training worked. This page reads Laya’s scores from
`evaluation/data/`, saved by `python -m evaluation.balanced score`, so
it renders in seconds without the model.

## 4. How good is each score?

Before any limit, a first question: does the score put right pairs above
wrong ones? This looks at **pairs**, all together, on the valid and test
parts.

| part  | score  | pairs | same | average precision \[bootstrap\] | AUC   |
|-------|--------|-------|------|---------------------------------|-------|
| valid | Splink | 350   | 150  | 0.897 \[0.852, 0.937\]          | 0.931 |
| valid | Laya   | 350   | 150  | 0.999 \[0.998, 1.000\]          | 1.000 |
| test  | Splink | 327   | 150  | 0.868 \[0.810, 0.913\]          | 0.907 |
| test  | Laya   | 327   | 150  | 0.996 \[0.992, 0.999\]          | 0.997 |

<img src="training_test_files/figure-commonmark/cell-10-output-1.png"
data-fig-alt="Precision against recall on the test pairs, for Splink and Laya, and their calibration curves" />

**Reading it.** On the left, the closer a curve stays to the top right,
the better: it links many right pairs before the first wrong ones. On
the right, a curve on the diagonal means the score can be read as a
probability; above it, the model is more careful than it says; below it,
more confident.

**Is Laya memorising?** If it were, it would make almost no mistakes on
the training pairs and many on the test pairs. The share of wrong
answers at 0.5, level by level:

| level | Splink: train | Splink: valid | Splink: test | Laya: train | Laya: valid | Laya: test |
|----|----|----|----|----|----|----|
| different 1: nothing similar | 0% | 0% | 0% | 0% | 2% | 0% |
| different 2: same brand or similar name | 3% | 0% | 0% | 0% | 0% | 0% |
| different 3: another number | 0% | 0% | 0% | 0% | 0% | 0% |
| different 4: another word | 49% | 34% | 54% | 1% | 4% | 10% |
| match 1: same name | 10% | 12% | 0% | 0% | 0% | 0% |
| match 2: written another way | 9% | 6% | 4% | 0% | 2% | 8% |
| match 3: in Portuguese | 71% | 78% | 78% | 0% | 4% | 4% |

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

**Laya, with LaBSE:** links from **0.9043**. The chosen limit and its
neighbours:

| limit  | wrong links | duplicates | cost            |
|--------|-------------|------------|-----------------|
| 0.9011 | 2           | 14         | 5 × 2 + 14 = 24 |
| 0.9043 | 1           | 14         | 5 × 1 + 14 = 19 |
| 0.9065 | 1           | 15         | 5 × 1 + 15 = 20 |

**Splink, with TF-IDF:** links from **0.7404**.

| limit  | wrong links | duplicates | cost              |
|--------|-------------|------------|-------------------|
| 0.6565 | 15          | 47         | 5 × 15 + 47 = 122 |
| 0.7404 | 3           | 52         | 5 × 3 + 52 = 67   |
| 0.7425 | 3           | 64         | 5 × 3 + 64 = 79   |

<img src="training_test_files/figure-commonmark/cell-13-output-1.png"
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
| Laya, with LaBSE | valid | 135 of 136 = 99.3% \[97.8%, 100.0%\] | 135 of 150 = 90.0% \[84.7%, 94.0%\] |
| Laya, with LaBSE | test | 180 of 184 = 97.8% \[95.7%, 99.5%\] | 180 of 233 = 77.3% \[72.1%, 82.0%\] |
| Splink, with TF-IDF | valid | 98 of 101 = 97.0% \[93.1%, 100.0%\] | 98 of 150 = 65.3% \[58.0%, 72.7%\] |
| Splink, with TF-IDF | test | 128 of 149 = 85.9% \[79.9%, 91.9%\] | 128 of 233 = 54.9% \[49.3%, 61.4%\] |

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
| same name | 50 | 100% | 50 of 50 = 100.0% \[100.0%, 100.0%\] | 100% | 100% | 50 of 50 = 100.0% \[100.0%, 100.0%\] | 100% |
| written another way | 75 | 97% | 74 of 75 = 98.7% \[96.0%, 100.0%\] | 100% | 100% | 75 of 75 = 100.0% \[100.0%, 100.0%\] | 100% |
| in Portuguese | 108 | 45% | 60 of 108 = 55.6% \[46.3%, 64.8%\] | 60% | 79% | 100 of 108 = 92.6% \[87.9%, 97.2%\] | 94% |
| look-alikes, same product | 25 | 92% | 24 of 25 = 96.0% \[88.0%, 100.0%\] | 100% | 100% | 25 of 25 = 100.0% \[100.0%, 100.0%\] | 100% |
| more Portuguese names | 58 | 40% | 28 of 58 = 48.3% \[36.2%, 60.3%\] | 55% | 76% | 53 of 58 = 91.4% \[84.5%, 98.3%\] | 95% |
| all | 233 | 74% | 184 of 233 = 79.0% \[74.2%, 84.1%\] | 82% | 90% | 225 of 233 = 96.6% \[94.0%, 98.7%\] | 97% |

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
| TF-IDF + Splink | 0.7404 | 252 of 378 = 66.7% \[61.6%, 71.7%\] | 21 | 105 |
| TF-IDF + Laya | 0.9340 | 283 of 378 = 74.9% \[70.4%, 79.1%\] | 3 | 92 |
| LaBSE + Splink | 0.7888 | 242 of 378 = 64.0% \[59.0%, 69.1%\] | 20 | 116 |
| LaBSE + Laya | 0.9043 | 324 of 378 = 85.7% \[82.3%, 89.2%\] | 4 | 50 |

**By group.** The 250 balanced entries have the same number of each
level; the look-alikes and the extra Portuguese names were written
separately. Right answers, and in brackets the wrong links:

| option          | balanced        | look-alike    | portuguese   |
|-----------------|-----------------|---------------|--------------|
| TF-IDF + Splink | 187 of 250 (11) | 57 of 70 (10) | 8 of 58 (0)  |
| TF-IDF + Laya   | 208 of 250 (1)  | 60 of 70 (1)  | 15 of 58 (1) |
| LaBSE + Splink  | 177 of 250 (10) | 55 of 70 (10) | 10 of 58 (0) |
| LaBSE + Laya    | 225 of 250 (3)  | 63 of 70 (1)  | 36 of 58 (0) |

**Is the difference real?** The difference in right answers between the
default and the light option, on the same test entries, with a bootstrap
interval:

LaBSE + Laya minus TF-IDF + Splink: **+19.0%** of the test entries
\[bootstrap +13.8%, +23.8%\]. The whole interval is above zero, so the
default is better on this test.

**By level,** the share of right answers on all test entries:

<img src="training_test_files/figure-commonmark/cell-20-output-1.png"
data-fig-alt="Share of right answers by level for the four options" />

**Who made each mistake?** A mistake on an entry whose product is in the
catalog comes either from the search, which did not bring the right
product among its 5 candidates, or from the model, which refused it or
chose another. A wrong link on a new product always comes from the
model.

| option | mistakes | the search missed the product | the model decided wrongly |
|----|----|----|----|
| TF-IDF + Splink | 126 | 49 | 77 |
| TF-IDF + Laya | 95 | 49 | 46 |
| LaBSE + Splink | 136 | 8 | 128 |
| LaBSE + Laya | 54 | 8 | 46 |

## 8. Where the default still fails

The wrong links and duplicates of LaBSE + Laya on the test, entry by
entry:

| outcome | group | level | entry_name | right_product | best_candidate | score |
|----|----|----|----|----|----|----|
| duplicate | balanced | in Portuguese | Pen Drive USB 128GB | USB Flash Drive 128GB | USB Flash Drive 128GB | 0.072 |
| duplicate | balanced | in Portuguese | Micro-ondas Panasonic Inverter | Microwave Panasonic Inverter | Microwave Panasonic Inverter | 0.793 |
| duplicate | balanced | in Portuguese | Esteira Ergométrica Dobrável | Treadmill Folding | Baby Carrier Ergonomic | 0.144 |
| duplicate | balanced | in Portuguese | Prensa Térmica para Estampar | Heat Press Machine | Heat Press Machine | 0.811 |
| duplicate | balanced | in Portuguese | Tênis de Basquete Jordan Retro | Basketball Shoes Jordan Retro | Basketball Shoes Jordan Retro | 0.783 |
| duplicate | balanced | in Portuguese | Regata Esportiva | Tank Top Athletic | Mouth Guard Sports | 0.054 |
| duplicate | balanced | in Portuguese | Camiseta de Compressão | Compression Shirt | Socks Compression | 0.872 |
| duplicate | balanced | in Portuguese | Espelho de Chão Corpo Inteiro | Mirror Full Length Floor | Humidifier Cool Mist Large | 0.044 |
| duplicate | balanced | in Portuguese | Centrífuga de Salada Grande | Salad Spinner Large | Salad Spinner Large | 0.854 |
| duplicate | balanced | in Portuguese | Tabela de Basquete Portátil | Basketball Hoop Portable | Basketball Hoop Portable | 0.890 |
| duplicate | balanced | in Portuguese | Colar Cervical | Neck Brace Cervical Collar | Neck Brace Cervical Collar | 0.891 |
| duplicate | portuguese | in Portuguese | Fonte de Alimentação EVGA 850W | Power Supply EVGA 850W | Power Supply EVGA 850W | 0.781 |
| duplicate | portuguese | in Portuguese | Jarra com Filtro de Água Brita | Water Filter Pitcher Brita | Water Filter Pitcher Brita | 0.879 |
| duplicate | portuguese | in Portuguese | Notebook ASUS ZenBook 14 | Laptop ASUS ZenBook 14 | Notebook Dell Inspiron | 0.057 |
| duplicate | portuguese | in Portuguese | Notebook Gamer MSI Raider | Gaming Laptop MSI Raider | Gaming Laptop MSI Raider | 0.054 |
| duplicate | portuguese | in Portuguese | Controle Remoto Universal Logitech Harmony | Universal Remote Logitech Harmony | Universal Remote Logitech Harmony | 0.894 |
| duplicate | portuguese | in Portuguese | Detector de Fumaça Inteligente Nest | Smart Smoke Detector Nest | Smart Smoke Detector Nest | 0.655 |
| duplicate | portuguese | in Portuguese | Máquina de Ruído Branco | White Noise Machine | White Noise Machine | 0.851 |
| duplicate | portuguese | in Portuguese | Tênis Casual Vans | Casual Sneakers Vans | Casual Sneakers Vans | 0.429 |
| duplicate | portuguese | in Portuguese | Moletom com Capuz | Hoodie Pullover | Hoodie Pullover | 0.755 |
| duplicate | portuguese | in Portuguese | Calça de Yoga Bootcut | Yoga Pants Bootcut | Yoga Pants Bootcut | 0.808 |
| duplicate | portuguese | in Portuguese | Travesseiro Triangular Antirrefluxo | Bed Wedge Pillow | Mattress Protector Waterproof | 0.083 |
| duplicate | portuguese | in Portuguese | Ferro a Vapor Rowenta | Steam Iron Rowenta | Steam Iron Rowenta | 0.110 |
| duplicate | portuguese | in Portuguese | Lixeira com Pedal | Trash Can Step Pedal | Trash Can Step Pedal | 0.445 |
| duplicate | portuguese | in Portuguese | Panos de Prato Kit com 8 | Kitchen Towels Set of 8 | Kitchen Towels Set of 8 | 0.602 |
| duplicate | portuguese | in Portuguese | Aparador de Grama com Fio de Nylon | Grass Trimmer String | Neck Gaiter Fleece | 0.084 |
| duplicate | portuguese | in Portuguese | Caixa Estanque para Câmera | Underwater Camera Housing | Camera Bag Shoulder | 0.883 |
| duplicate | portuguese | in Portuguese | Caneleira de Futebol | Soccer Shin Guards | Shoulder Pads Football | 0.607 |
| duplicate | portuguese | in Portuguese | Luvas de Hóquei | Hockey Gloves | Hockey Gloves | 0.900 |
| duplicate | portuguese | in Portuguese | Kit Apoios para Flexão | Push-Up Bars Set | Shoulder Brace Support | 0.311 |
| duplicate | portuguese | in Portuguese | Anilhas de Ferro Fundido | Weight Plates Cast Iron | Weight Plates Cast Iron | 0.874 |
| duplicate | portuguese | in Portuguese | Gaiola de Agachamento | Squat Rack Power Cage | Treadmill Folding | 0.095 |
| duplicate | portuguese | in Portuguese | Triturador de Comprimidos | Pill Crusher Grinder | Pill Crusher Grinder | 0.730 |
| duplicate | balanced | written another way | Apple iPad Pro Tablet 12.9 inch | Tablet iPad Pro 12.9” | Tablet iPad Pro 12.9” | 0.816 |
| duplicate | balanced | written another way | 128 GB USB Stick Flash Drive | USB Flash Drive 128GB | USB Flash Drive 128GB | 0.650 |
| duplicate | balanced | written another way | Panasonic Inverter Microwave Oven | Microwave Panasonic Inverter | Microwave Panasonic Inverter | 0.229 |
| duplicate | balanced | written another way | Brita Water Pitcher with Filter | Water Filter Pitcher Brita | Water Filter Pitcher Brita | 0.865 |
| duplicate | balanced | written another way | ASUS ZenBook 14 Laptop Computer | Laptop ASUS ZenBook 14 | Laptop ASUS ZenBook 14 | 0.900 |
| duplicate | balanced | written another way | MSI Raider Gaming Notebook | Gaming Laptop MSI Raider | Gaming Laptop MSI Raider | 0.057 |
| duplicate | balanced | written another way | Roland Electronic Drum Kit | Drum Set Electronic Roland | Drum Set Electronic Roland | 0.342 |
| duplicate | balanced | written another way | Roku Ultra Streaming Player | Streaming Device Roku Ultra | Streaming Device Roku Ultra | 0.198 |
| duplicate | balanced | written another way | OBD-2 Car Code Reader Scanner | Car Code Reader OBD2 | Car Code Reader OBD2 | 0.895 |
| duplicate | balanced | written another way | 8 Kitchen Towels Set | Kitchen Towels Set of 8 | Kitchen Towels Set of 8 | 0.858 |
| duplicate | balanced | written another way | Standard Folding Walker | Walker Folding Standard | Walker Folding Standard | 0.785 |
| duplicate | look-alike | written another way | iPhone 15 Pro Smartphone | iPhone 15 Pro | iPhone 15 Pro | 0.118 |
| duplicate | look-alike | written another way | Fone de Ouvido Sony WH-1000XM5 | Headphones Sony WH-1000XM5 | Headphones Sony WH-1000XM5 | 0.896 |
| duplicate | look-alike | written another way | PlayStation 5 | PlayStation 5 Console | PlayStation 5 Console | 0.722 |
| duplicate | look-alike | written another way | Apple Watch Series 9 | Smartwatch Apple Watch Series 9 | Smartwatch Apple Watch Series 9 | 0.871 |
| duplicate | look-alike | written another way | Relógio Apple Watch Series 9 | Smartwatch Apple Watch Series 9 | Smartwatch Apple Watch Series 9 | 0.879 |
| duplicate | look-alike | written another way | Placa de Vídeo RTX 4080 | Graphics Card RTX 4080 | Graphics Card RTX 4080 | 0.875 |
| wrong link | look-alike | another word | Cama Ortopédica para Cachorro Pequena | (a new product) | Orthopedic Dog Bed Large | 0.953 |
| wrong link | balanced | in Portuguese | Batedeira Planetária KitchenAid | Stand Mixer KitchenAid | Meat Grinder KitchenAid | 0.947 |
| wrong link | balanced | in Portuguese | Banco de Musculação Ajustável | Weight Bench Adjustable | Dumbbells Adjustable Pair | 0.957 |
| wrong link | balanced | in Portuguese | Lixeira de Compostagem para Bancada de Cozinha | Compost Bin Kitchen Counter | Bakeware Organizer Rack | 0.949 |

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
- **The limits come from 250 valid entries,** and the cost of 5 per
  wrong link is a choice.
- **Splink treats the fields as independent,** but brand and category
  are related, so its probabilities are rough.
- **Numbers written as words** (“GoPro Hero Doze”, twelve) are missed by
  both options: the training data has none.

What I would do about them is in [Next steps](next-steps.md).

## 11. What this page writes

`artifacts/matcher.json` holds Splink’s weights and limits, and a few
reference pairs with their scores, which a test uses to check that the
importer computes the same probabilities. Laya’s limit is written to
`artifacts/laya.json`.

Wrote `artifacts/matcher.json` (Splink links from 0.7404) and
`artifacts/laya.json` (Laya links from 0.9043).

To render this page again, from the repository root:

``` bash
uv run --extra evaluation quarto render evaluation/training_test.qmd --output-dir "$PWD/docs"
```

To compute the saved candidates and Laya’s scores again (this needs both
models, see the [setup](../README.md#setup)):

``` bash
uv run --extra evaluation --extra language python -m evaluation.balanced score
```
