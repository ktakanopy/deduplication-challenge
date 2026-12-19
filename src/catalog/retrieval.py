"""Retrievers: how the importer finds the catalog products that look like an entry.

A retriever is a strategy. The importer only calls `add` and `nearest`, so the way to search can
change without touching the rest:

    labse   LaBSE sentence embeddings. Finds translations ("Roteador" -> "Router"). The default.
            Needs `uv sync --extra language`.
    tfidf   character trigrams weighted by TF-IDF. Plain Python.

Pick one by name with `make_retriever`, or from the command line with `--retriever`.
"""

import math
from collections import Counter
from collections.abc import Sequence
from functools import cache
from importlib.util import find_spec
from typing import Protocol

from catalog.db import Product
from catalog.matcher import cosine, trigrams

LABSE = ("sentence-transformers/LaBSE", "836121a0533e5664b21c7aacc5d22951f2b8b25b")
# The files LaBSE cannot load without; the large ones are the weights.
LABSE_FILES = ("modules.json", "model.safetensors", "2_Dense/model.safetensors")

Hit = tuple[Product, float]  # a product and how similar it is to the name searched


class RetrieverError(ValueError):
    """The chosen retriever does not exist or cannot be started."""


class Retriever(Protocol):
    def add(self, products: Sequence[Product]) -> None:
        """Index products, so that `nearest` can return them."""

    def nearest(self, name: str, k: int) -> list[Hit]:
        """The k products most similar to `name`, best first, with their similarity.

        Ties go to the lower product id.
        """


class TfidfRetriever:
    """Cosine of TF-IDF character-trigram vectors.

    `product_counts` holds, for each trigram, how many products contain it. TF-IDF needs it to
    give rare trigrams more weight than common ones.
    """

    def __init__(self) -> None:
        self.trigrams: list[tuple[Product, Counter[str]]] = []
        self.product_counts: Counter[str] = Counter()

    def add(self, products: Sequence[Product]) -> None:
        for product in products:
            grams = trigrams(product.name)
            self.trigrams.append((product, grams))
            self.product_counts.update(grams.keys())

    def nearest(self, name: str, k: int) -> list[Hit]:
        query = trigrams(name)
        total = len(self.trigrams)
        # A trigram in few products says more about the name than one found everywhere.
        idf = {
            gram: math.log((1 + total) / (1 + self.product_counts[gram])) + 1
            for gram in self.product_counts.keys() | query.keys()
        }

        def tf_idf(grams: Counter[str]) -> dict[str, float]:
            return {gram: count * idf[gram] for gram, count in grams.items()}

        query_vector = tf_idf(query)
        scored = [(cosine(query_vector, tf_idf(g)), p.id, p) for p, g in self.trigrams]
        scored = sorted((s for s in scored if s[0] > 0), key=lambda s: (-s[0], s[1]))
        return [(product, similarity) for similarity, _, product in scored[:k]]


@cache
def labse_encoder():
    """The LaBSE model, loaded once per process: loading it takes seconds."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(LABSE[0], revision=LABSE[1])


class LabseRetriever:
    """Cosine of LaBSE embeddings of the product names.

    The vectors are normalized, so the cosine is a plain dot product. They are kept in memory:
    the catalog is small. A large catalog would need a vector index.
    """

    def __init__(self) -> None:
        self.encoder = labse_encoder()
        self.products: list[Product] = []
        self.vectors: list[list[float]] = []

    def encode(self, names: list[str]) -> list[list[float]]:
        return self.encoder.encode(names, normalize_embeddings=True, batch_size=64).tolist()

    def add(self, products: Sequence[Product]) -> None:
        if products:
            self.products.extend(products)
            self.vectors.extend(self.encode([p.name for p in products]))

    def nearest(self, name: str, k: int) -> list[Hit]:
        query = self.encode([name])[0]
        scored = [
            (sum(a * b for a, b in zip(query, vector)), product.id, product)
            for product, vector in zip(self.products, self.vectors)
        ]
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [(product, similarity) for similarity, _, product in scored[:k]]


RETRIEVERS = {"tfidf": TfidfRetriever, "labse": LabseRetriever}
DEFAULT_RETRIEVER = "labse"  # of the command line and the app


def setup_problem(name: str) -> str | None:
    """Why the retriever `name` cannot run yet, checked without loading it. None when it can.

    Without this, loading LaBSE would quietly start a 1.9 GB download.
    """
    if name != "labse":
        return None
    if find_spec("sentence_transformers") is None:
        return "LaBSE needs the language extra: uv sync --extra language"
    from huggingface_hub import try_to_load_from_cache

    for file in LABSE_FILES:
        if not isinstance(try_to_load_from_cache(LABSE[0], file, revision=LABSE[1]), str):
            return "LaBSE is not downloaded yet: run step 2 of the README's setup"
    return None


def make_retriever(name: str) -> Retriever:
    if name not in RETRIEVERS:
        raise RetrieverError(f"unknown retriever {name!r}; choose one of: {', '.join(RETRIEVERS)}")
    try:
        return RETRIEVERS[name]()
    except ImportError as error:
        raise RetrieverError(
            f"retriever {name!r} needs the language extra: uv sync --extra language"
        ) from error
