"""Text normalization and character-trigram vectors (standard library only)."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

_QUOTES = re.compile("[\"'`\u2018\u2019\u201c\u201d\u2032\u2033]")


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_name(text: str | None) -> str:
    """Same rule as the shared contract: NFKD, no accents, casefold, no quotes, single spaces."""
    if not text:
        return ""
    text = strip_accents(text).casefold()
    text = _QUOTES.sub("", text)
    return " ".join(text.split())


def trigram_key(text: str | None) -> str:
    """Retrieval key: lowercased, accent-stripped, whitespace collapsed (quotes kept)."""
    if not text:
        return ""
    return " ".join(strip_accents(text).lower().split())


def trigrams(text: str | None) -> Counter[str]:
    key = trigram_key(text)
    if not key:
        return Counter()
    padded = f"  {key} "
    return Counter(padded[i : i + 3] for i in range(len(padded) - 2))


def cosine(a: Counter[str], b: Counter[str], norm_a: float, norm_b: float) -> float:
    if not norm_a or not norm_b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(count * b.get(gram, 0) for gram, count in a.items())
    return dot / (norm_a * norm_b)


def norm(vector: Counter[str]) -> float:
    return math.sqrt(sum(count * count for count in vector.values()))
