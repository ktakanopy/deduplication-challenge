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

![A seller file goes through six steps: validate, exact name, retriever, matcher, decide and write. A table gives the limits of each matcher and the rows each of the five statuses writes](docs/images/flow.svg)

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
| **LaBSE** (default) | Find | Compares meaning. A multilingual model, used as published | Finds translations: the right product among the 5 candidates for 94% of Portuguese names | A 1.9 GB download; slower search as the catalog grows |
| **Laya** (default) | Decide | Reads both products and answers "same product?". A small model I fine-tuned | Tells close siblings apart: with LaBSE, 3 wrong links in 250 hard entries | Must be trained first; never asks a person, so a doubtful entry becomes a duplicate |
| TF-IDF | Find | Compares pieces of 3 letters | Instant, plain Python, nothing to download | Misses translations: the right product among the 5 candidates for only 62% of Portuguese names |
| Splink | Decide | Adds points for the name, numbers, brand and category | Every score can be explained; sends doubtful entries to a person | Trusts names that look alike: with TF-IDF, 83 wrong links in 250 hard entries |

**Why Laya.** The first version used TF-IDF and Splink. Splink trusts names that look alike, so it linked 35 of
45 new products, such as "iPhone 14 Pro", to an older sibling. Laya reads both products as text, so it notices
that one number or one word changes the product. Trained on harder, balanced pairs, it made 225 right decisions
out of 250 hard entries, against 128. How each model works: [Models and matching](docs/models.md). What I
tested and how Laya was trained: [Training and evaluation](docs/training.md).

**Which to use:**

- **LaBSE + Laya (default):** for names that vary a lot, other languages, or new versions such as iPhone 14
  and 15. It never asks a person: a doubtful entry becomes a new product.
- **TF-IDF + Splink:** for clean names, a small computer (no 3 GB of models), or when a person reviews the
  doubtful cases. It can link a new version to the old one with a high score.

On the supplied file both give the same result: 268 links and 1 new product. On 250 hard entries written to
test them, LaBSE + Laya made 225 right decisions and 3 wrong links; TF-IDF + Splink made 128 and 83
([details](docs/models.md#which-one-to-use)).

**Both have limits.** LaBSE + Laya never asks a person, so a doubtful entry becomes a duplicate, and both miss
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
| Training | About 1 minute on a MacBook with an M4 Pro chip. Longer without a GPU |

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
[`evaluation/portuguese.py`](evaluation/portuguese.py). It goes 3 times over the 1,050 training pairs of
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
  NEEDS_REVIEW   0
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

**3. Run the tests.**

```bash
uv run pytest -q
```

## Check the result

To see both decisions clearly, import [`examples/two_products.json`](examples/two_products.json). It has two
easy entries:

| The seller sends | In the catalog | Expected |
| --- | --- | --- |
| Mouse Logitech MX-Master | Mouse Logitech MX Master (product 6), without the hyphen | Linked to product 6 |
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
  NEEDS_REVIEW   0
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
| example-1 | 6 | Mouse Logitech MX Master |
| example-2 | 976 | Harmonica Hohner Special 20 |

The mouse was linked to the product already in the catalog, and the harmonica became product 976. Run the
import again and both entries are `ALREADY_LINKED`: nothing is written twice. TF-IDF + Splink gives the same
result. To see the score and the candidates of each entry, add `--json`.

## Project files

| Path | What it holds |
| --- | --- |
| [`data/`](data/) | The supplied files: the catalog (`catalog.db`) and the sellers' entries (`ProductEntry.json`) |
| [`src/catalog/`](src/catalog/) | The importer: command line, decision steps, retrievers, matchers and SQL |
| [`app/`](app/) | The browser app, which calls the importer |
| [`artifacts/`](artifacts/) | What the matchers read: weights, limits and the path of the Laya model |
| [`evaluation/`](evaluation/) | The labelled data, the training notebook and the experiments. The importer does not use it |
| [`docs/`](docs/) | The explanations and the decisions ([guide](#docs)) |
| [`tests/`](tests/) | The automated tests |
| [`research/wdc-laya/`](research/wdc-laya/README.md) | An earlier approach, archived |

## Docs

Start with the first three.

| Page | What it answers |
| --- | --- |
| [Models and matching](docs/models.md) | How an entry is compared and decided, step by step, and what LaBSE and Laya do |
| [Ambiguities and decisions](docs/ambiguities.md) | What the challenge left open, what I chose, and why |
| [Training and evaluation](docs/training.md) | The notebook section by section: data, metrics, charts, experiments, and why LaBSE and Laya won |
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
  stratified training data is one that worked ([experiment 3](docs/training.md#12-experiment-3-harder-balanced-data-and-laya)).
- The work was planned with an AI assistant (Claude Code) and split into briefs, kept in
  `docs/plans/`, each executed by a subagent: ingestion, labelled pairs, model fitting, and this
  cleanup.
- Each result was checked by rerunning the tests and the importer on the real files. After a
  review for over-engineering, the runtime was cut down to four modules. A fifth, the retrievers, came
  later with the experiments.
- An LLM labelled the pairs: the prompt is `evaluation/pairs/judge_prompt.md`, and every judged
  row records the model id and the prompt's SHA-256. The importer and the notebook never call
  an LLM.
- Still to verify by hand: the 52-pair label audit. Until it is filled, judge agreement with a
  person is unknown.

The earlier approach, entity extraction with a Laya model and Splink on WDC product titles, is
archived in [research/wdc-laya/](research/wdc-laya/README.md) with the reasons it was dropped.
