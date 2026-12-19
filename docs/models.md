# Models and matching

How the importer decides if a seller's product is already in the catalog, and the models it uses.

## One entry, step by step

This entry is in the supplied file. Its name is in Portuguese, and the catalog has it in English:

![Roteador WiFi 6 TP-Link is cleaned, has no exact match, LaBSE finds 5 candidates, Laya scores them, and the best one, Router WiFi 6 TP-Link, is linked](images/example-flow.svg)

1. **Clean the name.** Accents, capitals, quote marks and extra spaces are ignored.
2. **Exact name.** One product with the same cleaned name, and no conflicting brand: link it and stop. Several,
   which happens when the entry has no brand and the catalog has the name under two brands: a product is created,
   because nothing tells them apart and a guess could be a wrong link. This settles 266 of the 269 supplied entries, so most never reach the models.
3. **Find.** The retriever picks the 5 nearest products. What it misses, the next step never sees.
4. **Score.** The matcher says how likely each one is the same product, from 0 to 1.
5. **Decide.** The best score is compared with a limit: at or above it, link; below it, create.

Two models, because the jobs differ: searching looks at the whole catalog, so it must be quick. Deciding looks at
5 products, so it can be careful.

Brands are compared without punctuation or spaces, so `Levi's` equals `Levis`. A missing brand never conflicts.

## Find: LaBSE

**Compares meaning.** LaBSE is a neural network published by Google. It turns a name into a list of numbers, and
names with the same meaning get similar numbers, even in different languages. I use it as published.

![The same Portuguese name searched with labse, which finds the right product first, and with tfidf, which misses it](images/retrievers.svg)

On the 108 Portuguese names of the test, the right product was among the 5 candidates for 93% with LaBSE, and 56%
with TF-IDF.

## Decide: Laya

**Reads both products.** Laya is a neural network made to answer closed questions. It reads the two products, gets
the question "is it the same product?", and returns a probability. It does not write text. I trained it on 2,099
labelled pairs, the same number from each level of difficulty.

![The same pair scored by laya, which keeps the products apart, and by splink, which links them wrongly](images/matchers.svg)

Its weak points are doubtful cases, which become new products, and
[numbers written as Portuguese words](training.md#when-the-limit-cannot-help-numbers-written-as-words).

### How Laya's limit was chosen

Laya links from **0.9423**. That limit had the cheapest errors on the 500 validation entries:

![500 validation entries go through LaBSE and Laya, each best score is tried as the limit, the errors are priced, and the cheapest limit is kept](images/limit-flow.svg)

| Limit | Wrong links | Duplicates | Cost |
| ---: | ---: | ---: | ---: |
| 0.9421 | 10 | 44 | 10 × 5 + 44 = 94 |
| **0.9423** | **8** | **45** | **8 × 5 + 45 = 85** |
| 0.9424 | 8 | 46 | 8 × 5 + 46 = 86 |

**The 5 is my choice, not a measurement:** a wrong link is hard to notice, while a duplicate can be merged later.
Why a cost rule and not precision or recall is explained in [training.md](training.md#5-choosing-the-limits).

## What is written

![If the seller never sent this Id, the link is saved. If they did, the result is ALREADY_LINKED for the same product, and INVALID, nothing written, for another one](images/write-flow.svg)

A new product gets the seller's name, brand and category. Existing products are never changed.

## The light option: TF-IDF and Splink

For a computer that cannot run large models, or when every score must be explained:

- **TF-IDF** finds names that share pieces of 3 letters. It handles typing differences, but not translations.
- **Splink** adds or removes points for the name, numbers, brand and category. It links from 0.9156 and creates a
  product below, chosen with the same cost rule as Laya. The points are in [training.md](training.md#2-training-splink).

| Pair | 578 test entries: right | Wrong links | Duplicates |
| --- | ---: | ---: | ---: |
| `labse` + `laya` (default) | 471 | 6 | 101 |
| `tfidf` + `splink` | 362 | 22 | 194 |

On the supplied file both give the same counts.

## Which one to use

> **Rule of thumb:** use LaBSE + Laya when names vary a lot or new versions of products keep arriving. Use
> TF-IDF + Splink when the names are clean or the computer is small.

| Your situation | LaBSE + Laya (default) | TF-IDF + Splink |
| --- | :---: | :---: |
| Sellers write in another language | ✅ | |
| New versions arrive often, such as iPhone 14, 15 and 16 | ✅ | |
| A wrong link is expensive | ✅ | |
| Names are clean and close to the catalog | | ✅ |
| No room for about 3 GB of models | | ✅ |
| Every decision must be explained | | ✅ |

**Be careful:**

- **TF-IDF + Splink can be wrong and sure of it.** It linked 8 of the 45 look-alike new products to the wrong one,
  such as "iPhone 15 Pro Max" to "iPhone 15 Pro" (0.957), and it makes almost twice as many duplicates.
- **Neither asks for help.** What a model does not recognize becomes a new product, so look for duplicates from time
  to time.
- **The supplied file does not settle the choice.** Both give the same result on it, because 266 of its 269
  entries match by exact name. The differences come from [hard cases written to test them](training.md).

**If the catalog grows,** the choice stays the same, but the search must change. Time per entry that has no exact
match, on my computer (average of 20 Portuguese names; the larger catalog is the same one repeated 10 times):

| Step | 975 products | 9,750 products |
| --- | ---: | ---: |
| Find, LaBSE | 22 ms | 178 ms |
| Find, TF-IDF | 4 ms | 34 ms |
| Decide, Laya | 34 ms | 43 ms |
| Decide, Splink | 0.1 ms | 0.1 ms |

Finding grows with the catalog, because both searches compare the entry with every product. Deciding hardly
changes, because it always reads 5. For a large catalog I would keep LaBSE + Laya and add a vector index
([the plan](next-steps.md#scaling)).

## Limitations

What the importer gets wrong, and what the numbers do not prove. What I would do about each point is in
[Next steps](next-steps.md).

### The default: LaBSE and Laya

- **It is measured on hard entries, not on real sellers.** An LLM wrote many of those entries.
- **It never asks a person about a doubtful score.** Laya has one limit, so a doubtful entry becomes a new
  product: 101 of the 578 test entries became duplicates.
- **It is heavy:** about 3 GB of models, and Laya must be trained before the first import.
- **Numbers written as Portuguese words are missed, by both options.** "GoPro Hero Doze" (twelve)
  becomes a duplicate of "GoPro Hero 12"
  ([why](training.md#when-the-limit-cannot-help-numbers-written-as-words)).

### The light option: TF-IDF and Splink

- **It cannot tell which word changed.** Splink only sees how alike two names are. "iPhone 15 Pro Max" and
  "iPhone 15" both score 0.957 against "iPhone 15 Pro", above its limit, so they link wrongly: 22 wrong links in
  the 578 test entries.
- **Its limit is strict, so it creates many duplicates.** To keep wrong links few, it links only from 0.9156:
  "Apple iPhone 15 Pro" (0.84) becomes a duplicate of "iPhone 15 Pro". It linked 42% of the test entries whose
  product exists, against 68% for Laya.
- **Portuguese is mostly missed.** TF-IDF puts the right product among its 5 candidates for only 56% of the
  Portuguese test names, and Splink rarely links the rest. They become duplicates, the cheaper error.

### The evaluation

- **No label was checked by a person.** An LLM or the way a pair was built gave every label, and the 52-pair
  audit sheet is still empty ([how the labels were made](training.md#1-the-data)).
- **The hard cases are my guess** of how sellers write, and Claude wrote them for both training and test. Part
  of them was written after the first results were known ([how](training.md#1-the-data)).
- **The supplied file is easy:** 266 of its 269 entries match by exact name, so it cannot tell the options apart.

## How to run them

**Default.** Do the [setup](../README.md#setup), which downloads both models and trains Laya, then:

```bash
uv run catalog ingest --db /tmp/catalog.db --input data/ProductEntry.json
```

**Light option.** It needs only `uv sync --locked` and the copy of the catalog:

```bash
uv run catalog ingest --db /tmp/catalog.db --input data/ProductEntry.json --retriever tfidf --matcher splink
```

In the app, choose the models in the sidebar.

## Train again

Both are trained, and their limits chosen, by the training and evaluation report,
[`evaluation/training.qmd`](../evaluation/training.qmd). Rendering it needs [Quarto](https://quarto.org) and writes
[training.md](training.md).

**Splink.** Rendering the report trains it again on the balanced pairs, chooses its limit, and rewrites
`artifacts/matcher.json`:

```bash
uv run --extra evaluation quarto render evaluation/training.qmd --output-dir "$PWD/docs"
```

**Laya.** Run step 3 of the [setup](../README.md#setup). Then compute the saved candidates and scores again, and
render the report: it chooses Laya's limit again and writes it to [`artifacts/laya.json`](../artifacts/laya.json).
Another computer can give slightly different scores, so the limit may move a little.

```bash
uv run --extra evaluation --extra language python -m evaluation.balanced score
uv run --extra evaluation quarto render evaluation/training.qmd --output-dir "$PWD/docs"
```
