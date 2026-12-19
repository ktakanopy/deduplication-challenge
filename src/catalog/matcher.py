"""Text normalization, string similarity, and the matchers that score a pair.

A matcher is a strategy: the importer gives it an entry and the candidate products, and gets one
score per product (the probability that they are the same product). Two are available:

    splink  Fellegi-Sunter weights fitted with Splink, scored in plain Python from
            artifacts/matcher.json, without Splink, DuckDB or numpy installed.
    laya    A fine-tuned Laya model reads both products and answers "same product?". The default.
            Needs `uv sync --extra language` and the model in models/.

Pick one by name with `make_matcher`, or from the command line with `--matcher`.
"""

import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from typing import Protocol

from catalog.db import Product

# Straight and curly quotes, primes and backticks: `12.9''`, `12.9"` and `12.9″` all mean inches.
QUOTES = re.compile("[\"'`\u2018\u2019\u201c\u201d\u2032\u2033]")
NOT_ALPHANUMERIC = re.compile(r"[\W_]+")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
DIGIT = re.compile(r"\d")


# --- Normalization ----------------------------------------------------------------------------


def normalize_name(text: str | None) -> str:
    """Accent-free, casefolded, quote-free, single-spaced: "Câmera  12.9''" -> "camera 12.9"."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    without_accents = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(QUOTES.sub("", without_accents.casefold()).split())


def normalize_brand(text: str | None) -> str:
    """Like normalize_name, with all punctuation and spaces removed: Levi's == Levis."""
    return NOT_ALPHANUMERIC.sub("", normalize_name(text))


def brands_conflict(left: str | None, right: str | None) -> bool:
    """Two known brands that differ. A missing brand is not a conflict: many sellers omit it."""
    a, b = normalize_brand(left), normalize_brand(right)
    return bool(a and b and a != b)


def sorted_words(normalized: str) -> str:
    """The words of a normalized name that hold no digit, sorted, so word order carries no weight.

    "Clothes Drying Rack" and "Drying Rack for Clothes" then differ by one word. Tokens with
    digits ("16oz", "s23") are left to the numbers comparison, so they are not counted twice.
    """
    return " ".join(sorted(word for word in normalized.split() if not DIGIT.search(word)))


# --- String similarity ------------------------------------------------------------------------


def trigrams(text: str) -> Counter[str]:
    """Character trigrams of the normalized text, padded so word starts and ends count."""
    padded = f"  {normalize_name(text)} "
    return Counter(padded[i : i + 3] for i in range(len(padded) - 2))


def cosine(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    """Cosine similarity of two trigram vectors: 1 for the same direction, 0 for no overlap."""
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return sum(value * b.get(gram, 0.0) for gram, value in a.items()) / norm if norm else 0.0


def jaro_winkler(left: str, right: str, prefix_scale: float = 0.1) -> float:
    """Jaro-Winkler similarity in [0, 1], computed as jellyfish and DuckDB (so Splink) do.

    Half the out-of-order matches, rounded down, count as transpositions, and the common-prefix
    bonus (at most 4 characters) applies only when the Jaro similarity is above 0.7.
    """
    if left == right:
        return 1.0
    if not left or not right:
        return 0.0
    window = max(max(len(left), len(right)) // 2 - 1, 0)
    left_matched = [False] * len(left)
    right_matched = [False] * len(right)
    matches = 0
    for i, char in enumerate(left):
        for j in range(max(0, i - window), min(len(right), i + window + 1)):
            if not right_matched[j] and right[j] == char:
                left_matched[i] = right_matched[j] = True
                matches += 1
                break
    if not matches:
        return 0.0
    left_chars = [char for char, used in zip(left, left_matched) if used]
    right_chars = [char for char, used in zip(right, right_matched) if used]
    transpositions = sum(a != b for a, b in zip(left_chars, right_chars)) // 2
    jaro = (matches / len(left) + matches / len(right) + (matches - transpositions) / matches) / 3
    if jaro <= 0.7:
        return jaro
    prefix = 0
    for a, b in zip(left[:4], right[:4]):
        if a != b:
            break
        prefix += 1
    return jaro + prefix * prefix_scale * (1 - jaro)


# --- Comparison levels ------------------------------------------------------------------------
# The same levels the Splink model is fitted with (evaluation/fit.py), in Splink's order. Each
# field's first level is the most specific; "null" means nothing to compare (weight 0).
JW_THRESHOLDS = (0.95, 0.88, 0.75)
LEVELS = {
    "name": ("exact", "jw>=0.95", "jw>=0.88", "jw>=0.75", "else"),
    "numbers": ("null", "exact", "else"),
    "brand": ("null", "exact", "else"),
    "category": ("null", "exact", "else"),
}


def agreement(a: str, b: str) -> str:
    if not a or not b:
        return "null"
    return "exact" if a == b else "else"


def numbers_level(left: str, right: str) -> str:
    """A number on one side only is a disagreement: "Garden Hose" is not "Garden Hose 50 Feet"."""
    a, b = set(NUMBER.findall(left)), set(NUMBER.findall(right))
    if not a and not b:
        return "null"
    return "exact" if a == b else "else"


def comparison_levels(
    entry_name: str,
    entry_brand: str | None,
    entry_category: str | None,
    product_name: str,
    product_brand: str | None,
    product_category: str | None,
) -> dict[str, str]:
    """The comparison level of each field for one pair. Fitting and runtime both use this."""
    left, right = normalize_name(entry_name), normalize_name(product_name)
    left_words, right_words = sorted_words(left), sorted_words(right)
    if left_words == right_words:
        name = "exact"
    else:
        similarity = jaro_winkler(left_words, right_words)
        name = next((f"jw>={t}" for t in JW_THRESHOLDS if similarity >= t), "else")
    return {
        "name": name,
        "numbers": numbers_level(left, right),
        "brand": agreement(normalize_brand(entry_brand), normalize_brand(product_brand)),
        "category": agreement(normalize_brand(entry_category), normalize_brand(product_category)),
    }


# --- The fitted matcher -----------------------------------------------------------------------


class MatcherError(ValueError):
    """The matcher artifact is missing or malformed, or the matcher cannot be started."""


class Matcher(Protocol):
    """What the importer needs from a matcher. Anything with these four members will do."""

    link_threshold: float  # a best score at or above this links
    new_threshold: float  # a best score below this creates a product; in between: review
    top_k: int  # how many of the nearest products to score

    def score(self, entry, products: Sequence[Product]) -> list[float]:
        """One score in [0, 1] per product, in the same order: how likely it is the same product.

        `entry` is anything with name, brand and category attributes.
        """


def read_policy(policy: dict) -> tuple[float, float, int]:
    """The link threshold, the new-product threshold and top_k of an artifact's policy."""
    link, new, top_k = (
        float(policy["link_threshold"]),
        float(policy["new_threshold"]),
        int(policy["top_k"]),
    )
    if not 0 <= new <= link <= 1 or top_k < 1:
        raise MatcherError("matcher policy needs 0 <= new_threshold <= link_threshold <= 1")
    return link, new, top_k


@dataclass(frozen=True)
class SplinkMatcher:
    prior_weight: float  # log2 of the prior odds that a retrieved pair is a match
    weights: dict[str, dict[str, float]]  # field -> level -> log2(m / u)
    link_threshold: float
    new_threshold: float
    top_k: int

    def score(self, entry, products: Sequence[Product]) -> list[float]:
        return [match_probability(entry, product, self) for product in products]


def parse_matcher(document: dict) -> SplinkMatcher:
    """Read the Fellegi-Sunter parameters and the decision thresholds of matcher.json."""
    try:
        model, policy = document["model"], document["policy"]
        if model["type"] != "fellegi_sunter":
            raise MatcherError(f"model.type must be 'fellegi_sunter', got {model['type']!r}")
        weights = {}
        for field, levels in LEVELS.items():
            fitted = model["comparisons"][field]
            if set(fitted) != set(levels) - {"null"}:
                raise MatcherError(f"model.comparisons.{field} must have levels {levels}")
            weights[field] = {"null": 0.0}
            for level, parameters in fitted.items():
                weights[field][level] = math.log2(parameters["m"] / parameters["u"])
        prior = model["prior"]
        link, new, top_k = read_policy(policy)
        return SplinkMatcher(
            prior_weight=math.log2(prior / (1 - prior)),
            weights=weights,
            link_threshold=link,
            new_threshold=new,
            top_k=top_k,
        )
    except MatcherError:
        raise
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise MatcherError(f"invalid matcher artifact: {error!r}") from error


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MatcherError(f"cannot read matcher artifact {path}: {error}") from error


def load_matcher(path: Path) -> SplinkMatcher:
    return parse_matcher(read_json(path))


def match_probability(entry, product, matcher: SplinkMatcher) -> float:
    """Fellegi-Sunter: prior log-odds plus the weight log2(m/u) of each field's level.

    `entry` and `product` are anything with name, brand and category attributes.
    """
    levels = comparison_levels(
        entry.name, entry.brand, entry.category, product.name, product.brand, product.category
    )
    weight = matcher.prior_weight + sum(matcher.weights[f][level] for f, level in levels.items())
    z = weight * math.log(2)  # 2^w / (1 + 2^w) is the sigmoid of w * ln 2
    return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))


def decide(ranked: list[tuple[float, int]], matcher: Matcher) -> tuple[str, str]:
    """LINKED, CREATED or NEEDS_REVIEW from the (score, product id) pairs, best first.

    A false merge costs more than a duplicate (a duplicate can be merged later, a wrong link
    hides the seller's product), so a score between the two thresholds goes to a person.
    """
    if not ranked or ranked[0][0] < matcher.new_threshold:
        return "CREATED", "no candidate reaches the new-product threshold"
    best = ranked[0][0]
    if best >= matcher.link_threshold:
        return "LINKED", "best candidate reaches the link threshold"
    return "NEEDS_REVIEW", "best score is between the new-product and link thresholds"


# --- The Laya matcher -------------------------------------------------------------------------

# The question the model is trained and asked. Training (evaluation/) imports both from here, so
# a pair is read the same way when the model learns and when it decides.
QUESTION = {
    "same": {
        "type": "noul",
        "instructions": "Is the seller's product the same product as the catalog product?",
    }
}


def pair_text(name: str, brand: str | None, category: str | None, product: Product) -> str:
    """What Laya reads: both products, one per line."""
    seller = f"{name} | brand: {brand or 'unknown'} | category: {category or 'unknown'}"
    catalog = (
        f"{product.name} | brand: {product.brand or 'unknown'} "
        f"| category: {product.category or 'unknown'}"
    )
    return f"Seller product: {seller}\nCatalog product: {catalog}"


@dataclass(frozen=True)
class LayaMatcher:
    """Laya's answer to "same product?" for each pair.

    `agent` is a loaded Laya model: anything with `predict_batch`, as the Laya library has.
    """

    agent: object
    link_threshold: float
    new_threshold: float
    top_k: int

    def score(self, entry, products: Sequence[Product]) -> list[float]:
        if not products:
            return []
        texts = [pair_text(entry.name, entry.brand, entry.category, p) for p in products]
        answers = self.agent.predict_batch(texts, QUESTION, batch_size=32, sort_by_length=True)
        return [float(answer["answers"]["same"]["noul"]) for answer in answers]


def load_laya(path: Path) -> LayaMatcher:
    """Read artifacts/laya.json: the folder of the fine-tuned model and the decision policy."""
    document = read_json(path)
    try:
        model = Path(document["model"])
        link, new, top_k = read_policy(document["policy"])
    except (KeyError, TypeError, ValueError) as error:
        raise MatcherError(f"invalid matcher artifact: {error!r}") from error
    if not model.is_dir():
        raise MatcherError(
            f"the Laya model {model} does not exist; "
            "train it with: python -m evaluation.balanced finetune"
        )
    try:
        agent = laya_agent(str(model))
    except ImportError as error:
        raise MatcherError(
            "matcher 'laya' needs the language extra: uv sync --extra language"
        ) from error
    return LayaMatcher(agent, link, new, top_k)


@cache
def laya_agent(model: str):
    """The fine-tuned Laya model, loaded once per process: loading it takes seconds."""
    import laya

    return laya.load(model, compile=False)


# --- Choosing a matcher -----------------------------------------------------------------------

# name -> (file with the fitted numbers, how to read it)
MATCHERS: dict[str, tuple[Path, Callable[[Path], Matcher]]] = {
    "splink": (Path("artifacts/matcher.json"), load_matcher),
    "laya": (Path("artifacts/laya.json"), load_laya),
}
DEFAULT_MATCHER = "laya"  # of the command line and the app


def setup_problem(name: str, path: Path | None = None) -> str | None:
    """Why the matcher `name` cannot run yet, checked without loading it. None when it can."""
    if name != "laya":
        return None
    if find_spec("laya") is None:
        return "Laya needs the language extra: uv sync --extra language"
    try:
        model = Path(read_json(path or MATCHERS[name][0])["model"])
    except (MatcherError, KeyError, TypeError) as error:
        return f"Laya's settings cannot be read: {error}"
    if not model.is_dir():
        return f"Laya is not trained yet ({model} is missing): run step 3 of the README's setup"
    return None


def make_matcher(name: str, path: Path | None = None) -> Matcher:
    """The matcher called `name`, read from `path` (default: its file under artifacts/)."""
    if name not in MATCHERS:
        raise MatcherError(f"unknown matcher {name!r}; choose one of: {', '.join(MATCHERS)}")
    default, load = MATCHERS[name]
    return load(path or default)
