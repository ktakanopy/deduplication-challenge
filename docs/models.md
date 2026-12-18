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
