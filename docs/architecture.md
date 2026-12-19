# Architecture

How the code is organized, what runs once and what runs at every import, how one file goes through it, and the
decisions behind that shape. What the project does and how to run it is in the [README](../README.md).

## Overview

![cli.py and app/ call consolidate.py, which uses retrieval.py, matcher.py and db.py. Those read the LaBSE or TFIDF model, the artifacts and models folders, and catalog.db. Two scripts download the models and train Laya, and the training report fits Splink, before any import](images/architecture.svg)

The importer runs as one process against one SQLite file. Setup and training are separate: they run by hand,
once, and the importer only reads what they produce.

| Part | What it does |
| --- | --- |
| [`cli.py`](../src/catalog/cli.py) | Reads the command's options, starts the import and prints the report |
| [`consolidate.py`](../src/catalog/consolidate.py) | Runs the steps: validate, exact name, retriever, matcher, decide, write |
| [`retrieval.py`](../src/catalog/retrieval.py) | Finds the 5 nearest products. The `labse` model is downloaded; the `tfidf` one is built from the catalog names at each import |
| [`matcher.py`](../src/catalog/matcher.py) | Cleans names, scores each candidate with `splink` or `laya`, and applies the limits |
| [`db.py`](../src/catalog/db.py) | Holds the importer's SQL. Every value from a seller is sent as a parameter |
| [`app/`](../app/main.py) | The browser app. It runs the same steps on a temporary copy of the catalog ([below](#the-browser-app)) |
| [`scripts/`](../scripts/) | Setup, run once: `download_models.py` and `train_laya.py` ([below](#once-and-at-every-import)) |

## Once, and at every import

The default models need a setup step; the light option does not. The steps are in the
[README's setup](../README.md#setup).

| When | What runs | What it produces | Time |
| --- | --- | --- | --- |
| Once | `uv sync` with the `evaluation`, `language` and `app` extras | The Python libraries | Depends on the network |
| Once | [`scripts/download_models.py`](../scripts/download_models.py) | LaBSE and the Laya base model, in the Hugging Face cache, pinned to one version | About 1 to 4 minutes, for 2.4 GB |
| Once | [`scripts/train_laya.py`](../scripts/train_laya.py) | `models/laya-balanced`, Laya taught on 2,099 labelled pairs | About 3 minutes on an M4 Pro |
| Already done | The evaluation code in `evaluation/` | `artifacts/matcher.json` (Splink's weights and limit, written by [`training.qmd`](../evaluation/training.qmd)) and Laya's limit in `artifacts/laya.json` | Kept in the repository |
| Every import | `catalog ingest` or the app | Rows in `Product` and `SellerProduct`, and a report | Seconds |

What each import reads:

| File | Read by | Needed for |
| --- | --- | --- |
| `data/catalog.db`, or the copy given with `--db` | `db.py` | Always. A wrong path is an error, not a new empty catalog |
| `artifacts/matcher.json` | `matcher.py` | `--matcher splink` |
| `artifacts/laya.json` and the folder it names, `models/laya-balanced` | `matcher.py` | `--matcher laya`, the default |
| LaBSE in the Hugging Face cache | `retrieval.py` | `--retriever labse`, the default |
| Nothing | `retrieval.py` | `--retriever tfidf`: it is built from the catalog names at each import |

**A missing model is a clear error, not a silent download.** Before loading anything, the command line and the
app ask `setup_problem`, in `retrieval.py` and `matcher.py`, whether the chosen models are there. The command line
then stops with what is missing and how to import without it (`--retriever tfidf --matcher splink`), and the app
starts with the light option ([below](#the-browser-app)). Without this check, loading LaBSE would quietly download
1.9 GB.

## Data flow

![Flow from the JSON file through the six steps to the four statuses and the tables each one writes](images/flow.svg)

- Before the first entry, `db.py` makes `SellerProductId` a text column and adds two indexes. Existing
  `Product` rows are never modified.
- `INVALID` exists only in the report. Doubtful scores are not sent to a person: each model links or creates
  ([next steps](next-steps.md)).
- A created product joins the catalog in memory at once, so a later entry of the same file can link to it.
- With `--json`, the report also has the reason, the score and the candidates of each entry.
- Importing the same file again writes nothing: every entry is `ALREADY_LINKED`.

| Option of `catalog ingest` | Effect |
| --- | --- |
| `--db`, `--input` | The catalog to write to, and the seller file. Both must exist |
| `--retriever` | `labse` (default) or `tfidf` |
| `--matcher` | `laya` (default) or `splink`. With `none`, only exact names link |
| `--matcher-file` | Another file of fitted numbers than `artifacts/<matcher>.json` |
| `--json` | The report as one JSON object |

A small file to see both outcomes, one link and one new product, is
[`examples/two_products.json`](../examples/two_products.json) ([how to run it](../README.md#check-the-result)).

## The browser app

[`app/`](../app/) is a Streamlit page over the same importer. It adds no decision rule of its own.

| File | What it does |
| --- | --- |
| [`main.py`](../app/main.py) | The page: the models in the sidebar, the product form, and each step of the decision |
| [`workspace.py`](../app/workspace.py) | A temporary copy of `data/catalog.db`. The app writes only there, and "Reset the catalog" copies the original again |
| [`hard_cases.py`](../app/hard_cases.py) | Hard cases to try, taken from the evaluation files, with the right answer of each |

- **It checks the setup first.** If LaBSE or Laya is missing, the app starts with TF-IDF + Splink and says what
  to run. Choosing a missing model shows the problem and disables the buttons, so nothing starts a 1.9 GB download
  by surprise.
- **"Analyse only" writes nothing;** "Insert into catalog" writes to the copy, like one entry of a file.

## Decisions

### The models can be swapped

![consolidate.py depends on two contracts, Retriever and Matcher. TF-IDF and LaBSE follow the first, Splink and Laya the second](images/strategies.svg)

`consolidate.py` does not know which model it is using. A third way to search or to score is one new class
and one line in `RETRIEVERS` or `MATCHERS`.

- **Each matcher brings its own limit.** Splink links from 0.9156 and Laya from 0.9423, because their scores
  are on different scales. Both are chosen by the same cost rule.
- **The large libraries load only when chosen.** `tfidf` with `splink` needs only `pydantic` and `typer`.
  The rest come in optional groups (extras) of [`pyproject.toml`](../pyproject.toml):

  | Extra | Libraries | Needed for |
  | --- | --- | --- |
  | none | `pydantic`, `typer` | The importer with `tfidf` and `splink` |
  | `language` | `laya`, `sentence-transformers` | `labse` and `laya`, the defaults |
  | `app` | `streamlit` | The browser app |
  | `evaluation` | `splink`, `pandas`, `scikit-learn`, `matplotlib`, the Jupyter kernel that Quarto runs | The [training and evaluation report](training.md), and training Laya (with `language`) |
- **With `--matcher none`, only exact names link.** Every other valid entry creates a product.

What each model does is in [models.md](models.md).

### All of a file is saved, or none of it

![When all entries are processed the rows are committed. When an error happens midway, all rows are rolled back](images/transaction.svg)

**The problem.** An import writes one or two rows per entry. If it stopped in the middle, for example because
the disk is full, the first entries would be in the catalog and the rest would not. To repair that, someone would
have to find out which entries made it and which did not.

**The decision.** The importer writes the whole file inside one database transaction. A transaction is a group of
writes that the database keeps on hold until the end: either all of them are saved together (commit), or all of
them are thrown away (rollback). There is never a half-saved file.

**How to read the diagram:**

- **Top row, everything goes well.** Each entry is decided in turn. Entry 3 has no name, so it is marked
  `INVALID` in the report and skipped: that is not an error, and the import goes on. At the end, the rows of
  entries 1, 2 and 4 are saved together.
- **Bottom row, something breaks.** Entry 3 cannot be written because the disk is full. The import stops at once,
  entry 4 is never reached, and the rows already written for entries 1 and 2 are thrown away. The catalog is
  exactly as it was before the import.

**What to do after an error:** fix the cause and run the same command again. Nothing needs cleaning first.

**What counts as an error:** anything that stops the program, such as a disk or database problem, or a model that
cannot load. A bad entry in the file, such as a missing name, is not an error: it only becomes `INVALID`. A file
that is not a JSON list is refused before anything is written.

### Smaller decisions

| Decision | Why | Cost |
| --- | --- | --- |
| The whole catalog is loaded into memory | 975 products fit easily, and the code stays short | The first thing to change for a large catalog |
| The trained Splink model is a JSON file | The importer needs no Splink installed. The report saves reference pairs with Splink's scores, and checks that the importer gives the same ones | The scoring code exists twice, so a test compares it with those reference pairs |
| A wrong `--db` path is an error | SQLite would otherwise create an empty catalog | None |

**For a large catalog,** loading everything into memory and comparing each entry with every product are the parts
to change. The plan, with measured times, is in [Next steps: scaling](next-steps.md#scaling).

### Two imports at the same time

**The situation.** Someone opens two terminals and runs `catalog ingest` on the same catalog file at the same
time, for example with files from two sellers. Both sellers may send the same new product.

**What could go wrong.** Each import reads the whole catalog into memory before deciding. If both read it before
either one saves, the second import works from an old copy: it does not see the products the first one creates.
Both sellers' "Harmonica Hohner Special 20" would then be created, and the catalog would have it twice.

**How it is prevented.** SQLite lets only one program write to a file at a time, and an import takes that right
(the write lock) before it reads the catalog:

1. The first import takes the lock, reads the catalog, decides every entry and saves. Then it gives the lock back.
2. The second import asks for the lock and waits, without reading anything yet.
3. When the first one has saved, the second takes the lock and reads the catalog, now with the first one's
   products. The second seller's harmonica is linked to the product the first one created.
4. If the wait passes 60 seconds, the second import stops with `error: database is locked`. It has written
   nothing, so it can simply be run again.

**The migration is inside the lock too.** On a catalog that was never migrated, the first import rebuilds the
`SellerProduct` table. If the check ("is the table still empty?") and the rebuild were not under the same lock, a
second import could check, wait while the first one wrote its links, and then rebuild the table, deleting those
links. Because the migration runs after the lock is taken, the second import checks only when the first one has
finished, sees the table already migrated, and changes nothing.

Both problems were found and fixed after the first version. A test with the two sellers created the harmonica
twice, and a review forced the second case and lost 268 links. Taking the lock before anything else fixed both,
and the two tests now run with the others.

| Where | What happens there |
| --- | --- |
| [`db.py`, lines 31 to 38](../src/catalog/db.py#L31-L38) | The catalog is opened with a 60-second wait for the lock. Python's default, 5 seconds, is shorter than one import with LaBSE and Laya |
| [`consolidate.py`, lines 230 and 231](../src/catalog/consolidate.py#L230-L231) | `BEGIN IMMEDIATE` takes the lock at once. Only then does the migration run and the catalog get read |
| [`consolidate.py`, line 226](../src/catalog/consolidate.py#L226) | `with connection:` keeps every write of the file in one transaction: saved at the end, undone on any error |
| [`cli.py`, line 52](../src/catalog/cli.py#L52) | A lock still busy after 60 seconds is printed as `error: database is locked`, with exit code 1 |
| [`test_ingest.py`, line 207](../tests/test_ingest.py#L207) | Two imports with the same new product, started 0.1 seconds apart: one product created, the second seller linked to it |
| [`test_ingest.py`, line 244](../tests/test_ingest.py#L244) | Two first imports on a catalog never migrated: both sellers' links survive |

**The cost:** imports on the same file run one after the other, never in parallel. The browser app is not
affected: it writes to its own temporary copy of the catalog.

## Tests

`uv run pytest -q` takes a few seconds. No test loads LaBSE or Laya: small fakes take their place.

| File in [`tests/`](../tests/) | What it checks |
| --- | --- |
| `test_db.py` | The migration |
| `test_matching.py` | Cleaning names, scoring and deciding |
| `test_strategies.py` | Swapping retrievers and matchers, and the setup checks |
| `test_ingest.py` | The whole import, including the supplied file and two imports at the same time |
| `test_workspace.py`, `test_app.py` | The browser app, including its start without the models. Skipped without the `app` extra |
| `test_balanced.py` | The balanced data and how its entries are judged. Skipped without the `evaluation` extra |

Four tests are marked as known failures: other iPhones that Splink links to "iPhone 15 Pro".
