# Product Catalog Deduplication

An online store is becoming a marketplace: other stores (sellers) will offer their products next to
its own. Several sellers can offer the same product, and each one writes it in its own way:

| A seller sends | The catalog has | Same product? |
| --- | --- | --- |
| `Tablet iPad Pro 12.9''` | Tablet iPad Pro 12.9" | Yes, another quote mark |
| Roteador WiFi 6 TP-Link | Router WiFi 6 TP-Link | Yes, in Portuguese |
| iPhone 14 Pro | iPhone 15 Pro | No, another model |

Saving every entry as a new product would fill the catalog with duplicates. Linking too easily is
worse: it shows a seller under a product they do not sell. This project decides, for each entry,
whether the product already exists. The task is summarized in [CHALLENGE.md](CHALLENGE.md).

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

The browser app shows each step of a decision. Here a new "iPhone 14 Pro" is compared with the
catalog, and is correctly kept apart from "iPhone 15 Pro":

![The browser app: the strategies on the left, the product form in the middle, and on the right the candidates with their similarity and score, and the decision to create a new product](docs/images/app.png)

To open it, do the [setup](#setup), then [step 2 of How to run](#how-to-run).

## How it works

A marketplace receives product lists from many sellers. This importer reads such a list and
saves it to the SQLite catalog without duplicating products:

- If the product is already in the catalog, the seller is **linked** to it.
- If it is new, the product is **created** and the seller is linked to it.

On the supplied files (975 products, 269 seller entries), it finds the existing product for 268
entries and creates 1.

![Flow from the JSON file through the code modules to the five statuses and the tables each one writes](docs/images/flow.svg)

## Model flow and decision

![An entry goes through the exact name step, the retriever, the matcher and the decision, and ends as linked, needs review or created](docs/images/model-flow.svg)

1. **Exact name.** Names are compared without accents, letter case, quote marks or extra spaces.
   One catalog product with that name and no conflicting brand: `LINKED`. Several: `NEEDS_REVIEW`.
   This settles 266 of the 269 supplied entries.
2. **Retriever.** With no exact match, it finds the 5 nearest products: `tfidf` compares letters,
   `labse` compares meaning.
3. **Matcher.** It scores each of the 5, how likely is it the same product: `splink` adds up clues,
   `laya` reads both products.
4. **Decide.** The best score is compared with the limits of that matcher. In `NEEDS_REVIEW`
   nothing is written. The limits were chosen on validation data, counting a wrong link as worse
   than a duplicate: [Splink's](docs/training.md#splinks-limits),
   [Laya's](docs/models.md#how-layas-limit-was-chosen).

If this seller already sent this Id for the same product, the result is `ALREADY_LINKED` and
nothing is written.

What each model is, when to use it and how to run it: [Models and matching](docs/models.md).

### Which models to use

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
  entries match by exact name. The differences come from [hard cases written to test them](docs/training.md).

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
([the plan](docs/next-steps.md#scaling)).

## Docs

Start with the first three.

| Page | What it answers |
| --- | --- |
| [Models and matching](docs/models.md) | How an entry is compared and decided, step by step, and what LaBSE and Laya do |
| [Ambiguities and decisions](docs/ambiguities.md) | What the challenge left open, what I chose, and why |
| [What the notebook does](docs/evaluation.md) | A plain tour of the evaluation: data, training, conclusions, what changed |
| [Training and experiments](docs/training.md) | How Laya and Splink were trained, what I tested, and why LaBSE and Laya won |
| [Assumptions](docs/assumptions.md) | What I took as true, such as when a product counts as new |
| [Data model](docs/data-model.md) | The two tables and what changed in them |
| [Architecture](docs/architecture.md) | What each code module does |
| [Next steps](docs/next-steps.md) | What I would improve, including protection against SQL injection |
| [Glossary](GLOSSARY.md) | The terms used in these pages |

### Results in short

| Test | `tfidf` + `splink` | `labse` + `laya` |
| --- | --- | --- |
| Supplied file, 269 entries | 268 links, 1 new product | 268 links, 1 new product |
| 250 hard entries: right decisions | 128 | 225 |
| 250 hard entries: wrong links | 83 | 3 |

An LLM wrote many of the hard entries, and they are hard on purpose, so a real file would not give
these percentages. The full numbers are in [Evaluation](#evaluation) and
[training.md](docs/training.md).

### Why these decisions

| Decision | Why |
| --- | --- |
| In doubt, do not link | A duplicate can be merged later. A wrong link is hard to notice |
| Try the exact name first | It settles 266 of 269 entries without a model |
| LaBSE and Laya by default | Far better on hard cases: 225 of 250 right, against 128. The cost is about 3 GB of models and a training step |
| TF-IDF and Splink as the light option | Same result on the supplied file, with no large model, and every score can be explained |
| Keep the seller's Id as text | It is the seller's own key, and some Ids are not valid numbers or UUIDs |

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
> harder names ([which models to use](#which-models-to-use)).

**1. Install.**

```bash
uv sync --locked --extra evaluation --extra language --extra app
```

**2. Download the models.** They come from Hugging Face, need no account, and are pinned to one version.

```bash
uv run python -c "from catalog.retrieval import labse_encoder; labse_encoder()"      # LaBSE, 1.9 GB
uv run python -c "from evaluation.portuguese import laya_base; print(laya_base())"   # Laya, 680 MB
```

**3. Train Laya.** LaBSE is used as published, but Laya must learn to compare products. The trained model is too
large for the repository, so you create it here.

```bash
uv run python -m evaluation.balanced finetune
```

The script is [`evaluation/balanced.py`](evaluation/balanced.py), and the training settings are in `train_laya`, in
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

**1. Import the sellers' file.**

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

**2. Open the browser app.** It works on its own temporary copy of the catalog.

```bash
uv run streamlit run app/main.py
```

**3. Run the tests.**

```bash
uv run pytest -q
```

## Check the result

**Which products have the most sellers?** This is what consolidation is for: one product, several
sellers.

```bash
sqlite3 -header -column /tmp/catalog.db "
  SELECT p.Name AS Product, GROUP_CONCAT(DISTINCT s.SellerName) AS Sellers
  FROM Product p JOIN SellerProduct s ON s.ProductId = p.Id
  GROUP BY p.Id
  ORDER BY COUNT(DISTINCT s.SellerName) DESC, p.Id
  LIMIT 3;"
```

| Product | Sellers |
| --- | --- |
| Smart TV Samsung 55" | AudioPro, OutdoorGear, SmartHomeStore |
| Tablet iPad Pro 12.9" | OutdoorGear, KitchenPlus, GadgetZone |
| Smartphone Galaxy S23 | MegaStore, FitnessCenter |

**Were different spellings recognized?** FootwearHub sent "Roteador WiFi 6 TP-Link", in
Portuguese. It should be linked to the existing router, not added as a new product.

```bash
sqlite3 -header -column /tmp/catalog.db "
  SELECT p.Name AS Product, s.SellerName AS Seller
  FROM SellerProduct s JOIN Product p ON p.Id = s.ProductId
  WHERE s.SellerName = 'FootwearHub' AND p.Name LIKE '%TP-Link%';"
```

| Product | Seller |
| --- | --- |
| Router WiFi 6 TP-Link | FootwearHub |

## Evaluation

There were no labels: `SellerProduct` is empty. I built 7,996 labelled pairs from three sources:
each seller entry against its 5 nearest catalog products, each catalog product against its
nearest neighbours, and synthetic rewrites of catalog products. An LLM (Claude Opus 5.5) judged
2,113 pairs without seeing any score; the other 5,883 are labelled by construction. **No label
has been checked by a person yet**: the 52-pair audit sheet in `evaluation/data/audit.csv` is
empty. Every number below rests on judge or construction labels.

This table is about the light option, `tfidf` with `splink`. LaBSE and Laya are measured in
[training.md](docs/training.md).

| Measurement | Result |
| --- | --- |
| Model choice, validation (select half, 663 pairs) | Splink average precision 0.997 [0.994, 0.999]; name similarity alone 0.926 [0.901, 0.949] |
| Real test split, pairs at the link threshold | precision 0.938 [0.877, 0.986], recall 1.000; the 4 false merges are all "Broom and Dustpan Set" against "Mop and Bucket Set" (O-Cedar) |
| Real file, entries replayed against the gold answer | 268 correct links, 1 correct new product; 60/60 test entries (exact 95% CI [0.940, 1.000]) |
| Synthetic stress set, entries | 0 false merges in 177 (exact 95% CI [0.000, 0.021]); 165 linked, 8 to review, 4 duplicates |

Intervals are 95% bootstrap intervals over entries unless marked exact. The weights are in
[docs/training.md](docs/training.md#how-splink-was-trained). The full method and the error analysis are in the
executed notebook, [evaluation/consolidation.ipynb](evaluation/consolidation.ipynb).

## Limitations

**The default, `labse` with `laya`:**

- **It is measured on hard entries, not on real sellers.** An LLM wrote many of those entries.
- **It never asks a person about a doubtful score.** Laya has one limit, so a doubtful entry becomes a new
  product: 22 of the 250 hard entries became duplicates.
- **It is heavy:** about 3 GB of models, and Laya must be trained before the first import.
- **Numbers written as Portuguese words are missed, by both options.** "GoPro Hero Doze" (twelve)
  becomes a duplicate of "GoPro Hero 12"
  ([why](docs/training.md#when-the-limit-cannot-help-numbers-written-as-words)).

**The light option, `tfidf` with `splink`:**

- **The model alone over-trusts close siblings.** It scores "Compression Shirt" against
  "Compression Shorts" at 0.99 and "Hockey Stick Ice" against "Hockey Skates Ice" at 0.98. A new
  "iPhone 14 Pro" would link to "iPhone 15 Pro" (0.9996): words that hold digits are compared
  only through a numbers level, which the name level outweighs. On the supplied file the exact
  step prevents such errors; on genuinely new products it would not.
- **The model can undo the brand check.** The exact step refuses "Jeans 501 Original" by
  Wrangler against the same name by Levi's, but the model then links it (0.9454).
- **Portuguese translations that are not cognates are mostly missed**: pair recall 0.130 on
  the 23 such pairs in validation. They become duplicates, which is the cheaper error.

**The evaluation:**

- **The real test split is small and easy**: its 60 positives are all exact after
  normalization. The synthetic rewrites encode my guess at how sellers vary.

What I would do about them, and what else comes next: [Next steps](docs/next-steps.md).

## How AI was used

I designed the system and made the decisions. Claude Code wrote most of the code, in small steps that I reviewed.

1. **Design first.** Before any code, I drew the system in Excalidraw: the components, the data model, the
   technologies and the main decisions. The [sketch](docs/images/system-design-sketch.png) is the first plan. The
   project changed since then: for example, LaBSE took the place of BM25.
2. **Plan each part.** Whenever I could, I had Claude Code write a plan first, and reviewed it in Plannotator before
   any code was written. The main briefs are in [`docs/plans/`](docs/plans/).
3. **Build step by step, with two reviews.** After each part I reviewed the result, then asked another subagent to
   review it too. One of these reviews found too much engineering, and the importer became smaller.
4. **Test ideas before adopting them.** For each new feature I asked for hypotheses, tried them and compared the
   results. Some failed and were dropped. The stratified training data worked, and stayed
   ([experiments](docs/training.md)).

**AI also made data.** Claude labelled the training pairs and wrote the hard cases. The
[prompt](evaluation/pairs/judge_prompt.md) is in the repository, and every judged row records the model that answered.
The importer never calls an LLM service: LaBSE and Laya run on your computer.

**Still to do by a person:** check the 52 pairs of the label audit. Until then, I do not know how often Claude's labels
are right.

The earlier approach, entity extraction with a Laya model and Splink on WDC product titles, is
archived in [research/wdc-laya/](research/wdc-laya/README.md) with the reasons it was dropped.
