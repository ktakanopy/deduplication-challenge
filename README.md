# Product Catalog Deduplication

- [The problem](#the-problem)
- [Solution](#solution)
  - [The models, and why Laya](#the-models-and-why-laya)
  - [Browser app](#browser-app)
- [Setup](#setup)
- [How to run](#how-to-run)
- [Check the result](#check-the-result)
- [Project files](#project-files)
- [Docs](#docs)
- [How AI was used](#how-ai-was-used)

## The problem

This project answers a take-home challenge, summarized in [CHALLENGE.md](CHALLENGE.md).

An online store is becoming a marketplace: other stores, called sellers, will sell their products on it
next to the store's own. The store has a catalog of 975 products (`data/catalog.db`) and a first file from
its sellers with 269 entries (`data/ProductEntry.json`). Each entry has the seller's own Id, the seller's
name, and the product's name, brand and category.

The task is to import that file without duplicating products. Several sellers can sell the same product,
and each one writes it in their own way:

| A seller sends | The catalog has | Same product? |
| --- | --- | --- |
| `Tablet iPad Pro 12.9''` | Tablet iPad Pro 12.9" | Yes, another quote mark |
| Roteador WiFi 6 TP-Link | Router WiFi 6 TP-Link | Yes, in Portuguese |
| iPhone 14 Pro | iPhone 15 Pro | No, another model |

So, for each entry, the importer must decide:

- **The product is already in the catalog:** link the seller to it.
- **The product is new:** add it to the catalog, then link the seller to it.

Both mistakes have a cost. Saving every entry as new fills the catalog with duplicates. Linking too easily
is worse: it shows a seller under a product they do not sell, and nobody notices. There are no answers to
learn from either: the table of seller links starts empty.

## Solution

A command-line importer, `catalog ingest`, reads the seller file and writes it to the SQLite catalog in one
transaction. A browser app shows each decision step by step.

![A seller file goes through six steps: validate, exact name, retriever, matcher, decide and write. A table gives the limits of each matcher and the rows each of the four statuses writes](docs/images/flow.svg)

- **Exact name first.** Most entries match a catalog name once accents, letter case and quote marks are
  ignored: 266 of the 269.
- **LaBSE finds candidates.** For the rest, it finds the 5 nearest products by meaning, so "Roteador" finds
  "Router".
- **Laya scores them.** It is a small language model I fine-tuned to tell if two products are the same.
- **Link or create.** The entry is linked when the best score reaches Laya's limit, and created as a new
  product otherwise. The limit counts a wrong link as five times worse than a duplicate.

The steps, the models and the limits are explained in [Models and matching](docs/models.md).

### The models, and why Laya

The table below compares the four models.

| Model | Step | What it does | Pros | Cons |
| --- | --- | --- | --- | --- |
| **LaBSE** (default) | Find | Compares meaning. A multilingual model, used as published | Finds translations: the right product among the 5 candidates for 93% of Portuguese test names | A 1.9 GB download; slower search as the catalog grows |
| **Laya** (default) | Decide | Reads both products and answers "same product?". A small model I fine-tuned | Tells close siblings apart: with LaBSE, 6 wrong links in 578 test entries | Must be trained first; strict, so a doubtful entry becomes a duplicate (101 of 578) |
| TF-IDF | Find | Compares pieces of 3 letters | Instant, plain Python, nothing to download | Misses translations: the right product among the 5 candidates for only 56% of Portuguese test names |
| Splink | Decide | Adds points for the name, numbers, brand and category | Every score can be explained; no model to download | Cannot tell which word changed: with TF-IDF, 22 wrong links and 194 duplicates in 578 test entries |

**Why Laya.** The first version used TF-IDF and Splink, trained on easy pairs, and linked 35 of 45 new products,
such as "iPhone 14 Pro", to an older sibling. Trained on harder, balanced pairs, Splink learns that a number
matters, but it still only sees how alike two names are, not which word changed. Laya reads both products as text,
so it notices that one number or one word changes the product. On the test, LaBSE + Laya made 471 right decisions
out of 578, against 362 for TF-IDF + Splink. How each model works: [Models and matching](docs/models.md). What I
tested and how Laya was trained: [Training and evaluation](docs/training.md).

**Which to use:**

- **LaBSE + Laya (default):** for names that vary a lot, other languages, or new versions such as iPhone 14
  and 15. It never asks a person: a doubtful entry becomes a new product.
- **TF-IDF + Splink:** for clean names, or a small computer (no 3 GB of models). It creates more duplicates, and
  can still link a variant such as "iPhone 15 Pro Max" to "iPhone 15 Pro".

On the supplied file both give the same result: 268 links and 1 new product. On 578 hard test entries written to
test them, LaBSE + Laya made 471 right decisions and 6 wrong links; TF-IDF + Splink made 362 and 22
([details](docs/models.md#which-one-to-use)).

**Both have limits.** Neither asks a person about a doubtful score, so a doubtful entry becomes a duplicate, and both miss
numbers written as words, such as "GoPro Hero Doze". The hard entries were written by an LLM, and no label was
checked by a person. The full list: [Limitations](docs/models.md#limitations).

### Browser app

To make the decisions easy to follow, I built a simple browser app. It shows each step of a decision. Here a
new "iPhone 14 Pro" is compared with the catalog, and is correctly kept apart from "iPhone 15 Pro":

![The browser app: the strategies on the left, the product form in the middle, and on the right the candidates with their similarity and score, and the decision to create a new product](docs/images/app.png)

To open it, do the [setup](#setup), then [step 1 of How to run](#how-to-run).


## Setup

You need Python 3.11 or later, [uv](https://docs.astral.sh/uv/) and about 4 GB of free disk space for the
models. Do these four steps once, in order.

| Step | Time |
| --- | --- |
| Download | About 4 minutes at 100 Mbps, for 2.6 GB |
| Training | About 3 minutes on a MacBook with an M4 Pro chip. Longer without a GPU |

> **Want to skip the download and the training?** Use TF-IDF + Splink, which is ready to run. Install with
> `uv sync --locked --extra app`, go to step 4, and add `--retriever tfidf --matcher splink` to the import command. In
> the app, choose both in the sidebar. The result on the supplied file is the same, but it makes more mistakes on
> harder names ([which models to use](#the-models-and-why-laya)).

**1. Install.**

```bash
uv sync --locked --extra evaluation --extra language --extra app
```

**2. Download the models.** LaBSE (1.9 GB) and the Laya base model (680 MB) come from Hugging Face, need no
account, and are pinned to one version. A model already downloaded is skipped.

```bash
uv run python scripts/download_models.py
```

**3. Train Laya.** LaBSE is used as published, but Laya must learn to compare products. The trained model is too
large for the repository, so you create it here.

```bash
uv run python scripts/train_laya.py
```

The script is [`scripts/train_laya.py`](scripts/train_laya.py). It calls `finetune` in
[`evaluation/balanced.py`](evaluation/balanced.py), and the training settings are in `train_laya`, in
[`evaluation/portuguese.py`](evaluation/portuguese.py). It goes 3 times over the 2,099 training pairs of
`evaluation/data/balanced_pairs.jsonl` and saves the result in `models/laya-balanced`, replacing any model
already there.

**4. Copy the catalog.** The importer writes to the copy, so the original in `data/` stays clean.

```bash
cp data/catalog.db /tmp/catalog.db
```

To measure Laya's limit again after training, or to train Splink again, see
[Train again](docs/models.md#train-again).

## How to run

**1. Open the browser app (recommended).** It is the easiest way to see what the importer does: type a
product, or pick one of the hard cases, and see the candidates, their scores and the decision. It works on its
own temporary copy of the catalog, so `data/` is never changed. If the models are not set up yet, it starts with
TF-IDF + Splink and says what is missing.

```bash
uv run streamlit run app/main.py
```

**2. Or import the sellers' file from the command line.**

```bash
uv run catalog ingest --db /tmp/catalog.db --input data/ProductEntry.json
```

If you skipped the models:

```bash
uv run catalog ingest --db /tmp/catalog.db --input data/ProductEntry.json --retriever tfidf --matcher splink
```

Both print:

```text
269 entries
  LINKED         267
  ALREADY_LINKED 1
  CREATED        1
  INVALID        0
Product: 975 -> 976
SellerProduct: 0 -> 268

Created products:
  976  'Security Test Product' (MegaStore 09835342345-4678-9abc-def012345678)
```

The last lines show how many rows each table had before and after. Run the command again and all
269 entries are `ALREADY_LINKED`: nothing is written twice.

| Option | Effect |
| --- | --- |
| `--json` | Prints every entry with its status, reason, product and score |
| `--retriever`, `--matcher` | Choose the models: `labse` (default) or `tfidf`, and `laya` (default) or `splink` ([how to run them](docs/models.md#how-to-run-them)) |
| `--matcher none` | Uses exact names only. The two names in Portuguese are then created as duplicates (3 created instead of 1) |

**Optional: predict without a column.** `predict` shows what TF-IDF + Splink would decide if the
sellers had not sent the brand, the category or both. It writes nothing and needs no model. The app has the same
option, *Ignore when analysing*, when the matcher is `splink`.

```bash
uv run catalog predict --db data/catalog.db --input data/ProductEntry.json --ignore brand --ignore category
```

```text
269 entries, ignoring: brand, category
                 all columns  ignoring
  LINKED         268          267
  CREATED        1            2
  INVALID        0            0

Changed decisions: 1
  'Roteador WiFi 6 TP-Link': LINKED 21 (0.957) -> CREATED (0.897)
```

Without `--ignore`, it shows only the normal prediction. Each entry is predicted on its own, so an entry that
`ingest` reports as `ALREADY_LINKED` counts as `LINKED` here.

**3. Run the tests.**

```bash
uv run pytest -q
```

## Check the result

To see both decisions clearly, import [`examples/two_products.json`](examples/two_products.json). It has two
easy entries:

| The seller sends | In the catalog | Expected |
| --- | --- | --- |
| Headphones Sony WH1000XM5 | Headphones Sony WH-1000XM5 (product 9), with a hyphen | Linked to product 9 |
| Harmonica Hohner Special 20 | Nothing like it | Created as a new product |

```bash
cp data/catalog.db /tmp/example.db
uv run catalog ingest --db /tmp/example.db --input examples/two_products.json
```

```text
2 entries
  LINKED         1
  ALREADY_LINKED 0
  CREATED        1
  INVALID        0
Product: 975 -> 976
SellerProduct: 0 -> 2

Created products:
  976  'Harmonica Hohner Special 20' (DemoStore example-2)
```

Then see which product each entry points to:

```bash
sqlite3 -header -column /tmp/example.db "
  SELECT s.SellerProductId, p.Id AS ProductId, p.Name AS Product
  FROM SellerProduct s JOIN Product p ON p.Id = s.ProductId;"
```

| SellerProductId | ProductId | Product |
| --- | --- | --- |
| example-1 | 9 | Headphones Sony WH-1000XM5 |
| example-2 | 976 | Harmonica Hohner Special 20 |

The headphones were linked to the product already in the catalog, and the harmonica became product 976. Run the
import again and both entries are `ALREADY_LINKED`: nothing is written twice. TF-IDF + Splink gives the same
result. To see the score and the candidates of each entry, add `--json`.

## Project files

| Path | What it holds |
| --- | --- |
| [`data/`](data/) | The supplied files: the catalog (`catalog.db`) and the sellers' entries (`ProductEntry.json`) |
| [`src/catalog/`](src/catalog/) | The importer: command line, decision steps, retrievers, matchers and SQL |
| [`app/`](app/) | The browser app, which calls the importer |
| [`artifacts/`](artifacts/) | What the matchers read: weights, limits and the path of the Laya model |
| [`evaluation/`](evaluation/) | The labelled data, the training and evaluation report ([`training.qmd`](evaluation/training.qmd)) and the code it uses. The importer does not use it |
| [`docs/`](docs/) | The explanations and the decisions ([guide](#docs)) |
| [`tests/`](tests/) | The automated tests |
| [`research/wdc-laya/`](research/wdc-laya/README.md) | An earlier approach, archived |

## Docs

Start with the first three.

| Page | What it answers |
| --- | --- |
| [Models and matching](docs/models.md) | How an entry is compared and decided, step by step, and what LaBSE and Laya do |
| [Ambiguities and decisions](docs/ambiguities.md) | What the challenge left open, what I chose, and why |
| [Training and evaluation](docs/training.md) | How Splink and Laya were trained, how their limits were chosen, and how both options compare on the test, level by level. Generated from [`evaluation/training.qmd`](evaluation/training.qmd) |
| [Assumptions](docs/assumptions.md) | What I took as true, such as when a product counts as new |
| [Data model](docs/data-model.md) | The two tables and what changed in them |
| [Architecture](docs/architecture.md) | What each code module does |
| [Next steps](docs/next-steps.md) | What I would improve, including protection against SQL injection |
| [Glossary](GLOSSARY.md) | The terms used in these pages |

## How AI was used

- **I started with a design.** Before any code, I drew the system in Excalidraw, with its components,
  specifications and decisions ([sketch](docs/images/system-design-sketch.png)).
- **Then I used Claude Code to build it, one part at a time.** After each part, I reviewed the result and asked
  another subagent to review it too.
- **I planned before building.** Whenever I could, I reviewed the plan in Plannotator first.
- **For each new feature, I asked for hypotheses.** I tested them and compared the new results with the old ones. The
  stratified training data is one that worked ([the data](docs/training.md#1-the-data)).
- The work was planned with an AI assistant (Claude Code) and split into briefs, kept in
  `docs/plans/`, each executed by a subagent: ingestion, labelled pairs, model fitting, and this
  cleanup.
- Each result was checked by rerunning the tests and the importer on the real files. After a
  review for over-engineering, the runtime was cut down to four modules. A fifth, the retrievers, came
  later with the experiments.
- An LLM labelled the pairs: the prompt is `evaluation/pairs/judge_prompt.md`, and every judged
  row records the model id and the prompt's SHA-256. The importer and the evaluation never call
  an LLM.
- Still to verify by hand: the 52-pair label audit. Until it is filled, judge agreement with a
  person is unknown.

The earlier approach, entity extraction with a Laya model and Splink on WDC product titles, is
archived in [research/wdc-laya/](research/wdc-laya/README.md) with the reasons it was dropped.
