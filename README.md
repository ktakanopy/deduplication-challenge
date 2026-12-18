# Catalog consolidation

A marketplace receives product lists from many sellers. This importer reads such a list and
saves it to the SQLite catalog without duplicating products:

- If the product is already in the catalog, the seller is **linked** to it.
- If it is new, the product is **created** and the seller is linked to it.

On the supplied files (975 products, 269 seller entries), it finds the existing product for 268
entries and creates 1.

![Flow from the JSON file through the code modules to the five statuses and the tables each one writes](docs/flow.svg)

## How to run

You need Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

**1. Install, and make a copy of the catalog.** The importer writes to the copy, so the original
in `data/` stays clean.

```bash
uv sync --locked
cp data/catalog.db /tmp/catalog.db
```

**2. Import the sellers' file.**

```bash
uv run catalog ingest --db /tmp/catalog.db --input data/ProductEntry.json --matcher artifacts/matcher.json
```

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
| without `--matcher` | Uses exact names only. The two names in Portuguese are then created as duplicates (3 created instead of 1) |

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

## How a decision is made

1. **Exact name.** Names are compared without accents, letter case, quote marks or extra spaces.
   One catalog product with that name and no conflicting brand: `LINKED`. Several: `NEEDS_REVIEW`.
2. **Model.** With no exact match, the model gives each of the 5 nearest products a probability
   of being the same product. The best probability decides:

   | Best probability | Result |
   | --- | --- |
   | 0.5 or more | `LINKED` |
   | below 0.173 | `CREATED` |
   | anything else | `NEEDS_REVIEW`, nothing is written |

3. **Write.** If this seller already sent this Id for the same product, the result is
   `ALREADY_LINKED` and nothing is written.

The model was trained with Splink on labelled pairs. The importer only reads the resulting
weights from `artifacts/matcher.json`.

## Documentation

| Page | What it answers |
| --- | --- |
| [Assumptions](docs/assumptions.md) | What I took as true, such as when a product counts as new |
| [Ambiguities and decisions](docs/ambiguities.md) | What the challenge left open, what I chose, and why |
| [Data model](docs/data-model.md) | The two tables and what changed in them |
| [Matching](docs/matching.md) | How names are compared and scored |
| [What the notebook does](docs/evaluation.md) | A plain tour of the evaluation: data, training, conclusions, what changed |
| [Training](docs/training.md) | How the data was analysed and labelled, and how the model was trained |
| [Architecture](docs/architecture.md) | What each code module does |

## Evaluation

There were no labels: `SellerProduct` is empty. I built 7,996 labelled pairs from three sources:
each seller entry against its 5 nearest catalog products, each catalog product against its
nearest neighbours, and synthetic rewrites of catalog products. An LLM (Claude Opus 5.5) judged
2,113 pairs without seeing any score; the other 5,883 are labelled by construction. **No label
has been checked by a person yet**: the 52-pair audit sheet in `evaluation/data/audit.csv` is
empty. Every number below rests on judge or construction labels.

| Measurement | Result |
| --- | --- |
| Model choice, validation (select half, 663 pairs) | Splink average precision 0.997 [0.994, 0.999]; name similarity alone 0.926 [0.901, 0.949] |
| Real test split, pairs at the link threshold | precision 0.938 [0.877, 0.986], recall 1.000; the 4 false merges are all "Broom and Dustpan Set" against "Mop and Bucket Set" (O-Cedar) |
| Real file, entries replayed against the gold answer | 268 correct links, 1 correct new product; 60/60 test entries (exact 95% CI [0.940, 1.000]) |
| Synthetic stress set, entries | 0 false merges in 177 (exact 95% CI [0.000, 0.021]); 165 linked, 8 to review, 4 duplicates |

Intervals are 95% bootstrap intervals over entries unless marked exact. The full method, the
weights and the error analysis are in [docs/training.md](docs/training.md) and the executed
notebook [evaluation/consolidation.ipynb](evaluation/consolidation.ipynb).

To train the model again, run the notebook. It rewrites `artifacts/matcher.json`:

```bash
uv sync --locked --extra evaluation
uv run --extra evaluation jupyter nbconvert --to notebook --execute --inplace evaluation/consolidation.ipynb
```

## Limitations and next steps

- **The model alone over-trusts close siblings.** It scores "Compression Shirt" against
  "Compression Shorts" at 0.99 and "Hockey Stick Ice" against "Hockey Skates Ice" at 0.98. A new
  "iPhone 14 Pro" would link to "iPhone 15 Pro" (0.9996): words that hold digits are compared
  only through a numbers level, which the name level outweighs. On the supplied file the exact
  step prevents such errors; on genuinely new products it would not.
- **The model can undo the brand check.** The exact step refuses "Jeans 501 Original" by
  Wrangler against the same name by Levi's, but the model then links it (0.9454).
- **Portuguese translations that are not cognates are mostly missed**: pair recall 0.130 on
  the 23 such pairs in validation. They become duplicates, which is the cheaper error.
- **The real test split is small and easy**: its 60 positives are all exact after
  normalization. The synthetic rewrites encode my guess at how sellers vary.
- **Next steps:** fill the label audit; a review queue UI that feeds decisions back as labels;
  a numbers-must-agree rule and a brand-conflict veto on the model's links; an LLM judge or a
  translation step only for the review band; enrich catalog products from seller data under
  review; SQLite's FTS5 index instead of an in-memory scan for a larger catalog
  ([measured here](docs/matching.md#why-tf-idf-on-trigrams-and-what-would-replace-it)); a
  lock or per-seller partitioning for concurrent importers (today one file is one transaction).

## How AI was used

- The work was planned with an AI assistant (Claude Code) and split into briefs, kept in
  `docs/plans/`, each executed by a subagent: ingestion, labelled pairs, model fitting, and this
  cleanup.
- Each result was checked by rerunning the tests and the importer on the real files. After a
  review for over-engineering, the runtime was cut down to four modules.
- An LLM labelled the pairs: the prompt is `evaluation/pairs/judge_prompt.md`, and every judged
  row records the model id and the prompt's SHA-256. The importer and the notebook never call
  an LLM.
- Still to verify by hand: the 52-pair label audit. Until it is filled, judge agreement with a
  person is unknown.

The earlier approach, entity extraction with a Laya model and Splink on WDC product titles, is
archived in [research/wdc-laya/](research/wdc-laya/README.md) with the reasons it was dropped.
