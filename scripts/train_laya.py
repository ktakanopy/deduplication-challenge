"""Teach Laya to answer "is it the same product?", and save it in models/laya-balanced.

    uv run python scripts/train_laya.py

It goes 3 times over the 2,099 training pairs of evaluation/data/balanced_pairs.jsonl. That takes
about 3 minutes on a MacBook with an M4 Pro chip, longer without a GPU. A model already in
models/laya-balanced is replaced. Run scripts/download_models.py first; without it, the Laya base
model is downloaded here.

The importer reads the result through artifacts/laya.json. Its limit is chosen by
evaluation/training.qmd: to choose it again, see docs/models.md#train-again.
"""

import sys
import time
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # for the evaluation package, which is not installed

INSTALL = "uv sync --locked --extra evaluation --extra language --extra app"


def main() -> None:
    if any(find_spec(name) is None for name in ("laya", "pandas")):
        sys.exit(f"The training libraries are not installed. Run first: {INSTALL}")
    from catalog import matcher
    from evaluation import balanced

    print(f"Training Laya; the result goes to {balanced.LAYA.relative_to(ROOT)}…", flush=True)
    start = time.monotonic()
    balanced.finetune()
    print(f"Done in {time.monotonic() - start:.0f} s.")
    problem = matcher.setup_problem("laya", ROOT / "artifacts" / "laya.json")
    if problem:
        sys.exit(f"The importer cannot use the model yet: {problem}")
    print("The importer and the app can now use labse and laya.")


if __name__ == "__main__":
    main()
