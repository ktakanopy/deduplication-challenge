"""Download the two published models the default option needs, each pinned to one version.

    uv run python scripts/download_models.py

LaBSE (1.9 GB) finds the candidates. Laya (680 MB) is the base model that train_laya.py teaches to
compare products. Both come from Hugging Face and need no account. A model already downloaded is
not fetched again.
"""

import sys
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # for the evaluation package, which is not installed

INSTALL = "uv sync --locked --extra evaluation --extra language --extra app"


def main() -> None:
    if any(find_spec(name) is None for name in ("sentence_transformers", "laya", "pandas")):
        sys.exit(f"The models' libraries are not installed. Run first: {INSTALL}")
    from catalog import retrieval
    from evaluation import portuguese

    if retrieval.setup_problem("labse") is None:
        print("LaBSE: already downloaded")
    else:
        print("LaBSE: downloading about 1.9 GB…", flush=True)
        retrieval.labse_encoder()
        print("LaBSE: done")
    print("Laya base: checking, and downloading about 680 MB if needed…", flush=True)
    print(f"Laya base: ready in {portuguese.laya_base()}")
    print("Next: uv run python scripts/train_laya.py")


if __name__ == "__main__":
    main()
