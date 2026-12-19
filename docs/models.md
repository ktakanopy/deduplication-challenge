# Models and matching

How the importer decides if a seller's product is already in the catalog, and the models it uses.

## One entry, step by step

This entry is in the supplied file. Its name is in Portuguese, and the catalog has it in English:

![Roteador WiFi 6 TP-Link is cleaned, has no exact match, LaBSE finds 5 candidates, Laya scores them, and the best one, Router WiFi 6 TP-Link, is linked](images/example-flow.svg)

1. **Clean the name.** Accents, capitals, quote marks and extra spaces are ignored.
2. **Exact name.** One product with the same cleaned name, and no conflicting brand: link it and stop. Several:
   a person decides. This settles 266 of the 269 supplied entries, so most never reach the models.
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

On 201 Portuguese names, the right product was among the 5 candidates for 94% with LaBSE, and 62% with TF-IDF.

## Decide: Laya

**Reads both products.** Laya is a neural network made to answer closed questions. It reads the two products, gets
the question "is it the same product?", and returns a probability. It does not write text. I trained it on 1,050
labelled pairs, the same number from each level of difficulty.

![The same pair scored by laya, which keeps the products apart, and by splink, which links them wrongly](images/matchers.svg)

Its weak points are doubtful cases, which become new products instead of going to a person, and
[numbers written as Portuguese words](training.md#when-the-limit-cannot-help-numbers-written-as-words).

### How Laya's limit was chosen

Laya links from **0.9043**. That limit had the cheapest errors on validation data:

![250 validation entries go through LaBSE and Laya, each best score is tried as the limit, the errors are priced, and the cheapest limit is kept](images/limit-flow.svg)

| Limit | Wrong links | Duplicates | Cost |
| ---: | ---: | ---: | ---: |
| 0.8086 | 4 | 5 | 4 × 5 + 5 = 25 |
| **0.9043** | **1** | **14** | **1 × 5 + 14 = 19** |
| 0.9340 | 0 | 23 | 0 × 5 + 23 = 23 |

**The 5 is my choice, not a measurement:** a wrong link is hard to notice, while a duplicate can be merged later.

## What is written

![If the seller never sent this Id, the link is saved. If they did, the result is ALREADY_LINKED for the same product and NEEDS_REVIEW for another one](images/write-flow.svg)

A new product gets the seller's name, brand and category. Existing products are never changed.

## The light option: TF-IDF and Splink

For a computer that cannot run large models, or when every score must be explained:

- **TF-IDF** finds names that share pieces of 3 letters. It handles typing differences, but not translations.
- **Splink** adds or removes points for the name, numbers, brand and category. It links from 0.5, creates below
  0.173, and sends the cases in between to a person. The points are in [training.md](training.md#how-splink-was-trained).

| Pair | 250 hard entries: right | Wrong links |
| --- | ---: | ---: |
| `labse` + `laya` (default) | 225 | 3 |
| `tfidf` + `splink` | 128 | 83 |

On the supplied file both give the same counts.

## Which one to use

> **Rule of thumb:** use LaBSE + Laya when names vary a lot or new versions of products keep arriving. Use
> TF-IDF + Splink when the names are clean, the computer is small, or a person must review the doubtful cases.

| Your situation | LaBSE + Laya (default) | TF-IDF + Splink |
| --- | :---: | :---: |
| Sellers write in another language | ✅ | |
| New versions arrive often, such as iPhone 14, 15 and 16 | ✅ | |
| A wrong link is expensive | ✅ | |
| Names are clean and close to the catalog | | ✅ |
| No room for about 3 GB of models | | ✅ |
| Every decision must be explained | | ✅ |
| A person can review the doubtful cases | | ✅ |

**Be careful:**

- **TF-IDF + Splink can be wrong and sure of it.** It linked 35 of 45 similar new products to the wrong one, most
  with high scores, so they never reached a person.
- **LaBSE + Laya never asks for help.** What it does not recognize becomes a new product, so look for duplicates
  from time to time.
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
  product: 22 of the 250 hard entries became duplicates.
- **It is heavy:** about 3 GB of models, and Laya must be trained before the first import.
- **Numbers written as Portuguese words are missed, by both options.** "GoPro Hero Doze" (twelve)
  becomes a duplicate of "GoPro Hero 12"
  ([why](training.md#when-the-limit-cannot-help-numbers-written-as-words)).

### The light option: TF-IDF and Splink

- **The model alone over-trusts close siblings.** It scores "Compression Shirt" against
  "Compression Shorts" at 0.99 and "Hockey Stick Ice" against "Hockey Skates Ice" at 0.98. A new
  "iPhone 14 Pro" would link to "iPhone 15 Pro" (0.9996): words that hold digits are compared
  only through a numbers level, which the name level outweighs. On the supplied file the exact
  step prevents such errors; on genuinely new products it would not.
- **The model can undo the brand check.** The exact step refuses "Jeans 501 Original" by
  Wrangler against the same name by Levi's, but the model then links it (0.9454).
- **Portuguese translations that are not cognates are mostly missed**: pair recall 0.130 on
  the 23 such pairs in validation. They become duplicates, which is the cheaper error.

### The evaluation

- **No label was checked by a person.** An LLM or the way a pair was built gave every label, and the 52-pair
  audit sheet is still empty ([how the labels were made](evaluation.md#how-the-training-data-was-made)).
- **The real test split is small and easy**: its 60 positives are all exact after
  normalization. The synthetic rewrites encode my guess at how sellers vary.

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

**Laya.** Run step 3 of the [setup](../README.md#setup). Training does not change the limit in
[`artifacts/laya.json`](../artifacts/laya.json), which was measured with my trained model, and another computer can
give slightly different scores. To measure again, run the command below and then section 12 of the
[notebook](../evaluation/consolidation.ipynb), and copy the new limit (LaBSE with Laya) to the file by hand:

```bash
uv run python -m evaluation.balanced score
```

**Splink.** Its weights are already in the repository. This runs the notebook, which rewrites
`artifacts/matcher.json`:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace evaluation/consolidation.ipynb
```
