import json
import re
import unicodedata
from decimal import Decimal
from pathlib import Path

from catalog.models import ProductText

INSTRUCTIONS = {
    "brand": "Choose the manufacturer brand of the item being sold.",
    "model_number": (
        "Choose the explicit product model code or manufacturer part number of the item sold. "
        "Exclude specifications, family names without a product code, and compatible items."
    ),
    "capacity_gb": (
        "Choose the installed storage or graphics memory in GB. "
        "Exclude transfer rates, cache, ordinary system RAM, and other measurements."
    ),
}
ABSENT = "Not stated or not applicable"
WORDS = re.compile(r"[^\W_]+(?:[-/][^\W_]+)*")
CAPACITY = re.compile(
    r"(?<![\w.])(\d+(?:[.,]\d+)?)\s*-?\s*(tb|gb|mb|g)(?:(?=ddr[3-7])|(?!\w|\s*/s))",
    re.I,
)


def comparable(field: str, value):
    if value is None:
        return None
    if field == "capacity_gb":
        return Decimal(str(value))
    text = unicodedata.normalize("NFKC", value).casefold()
    return "".join(character for character in text if character.isalnum())


def _candidates(product: ProductText, brands: list[str]) -> dict[str, dict]:
    snippets = [product.title, (product.description or "")[:850]]
    text = "\n".join(snippets)
    brand_candidates = [
        brand for brand in brands if re.search(rf"(?<!\w){re.escape(brand)}(?!\w)", text, re.I)
    ]
    if product.brand:
        brand_candidates.insert(0, product.brand)
    for snippet in snippets:
        words = WORDS.findall(snippet)
        brand_candidates.extend(" ".join(words[:n]) for n in (1, 2) if len(words) >= n)

    codes = []
    named_codes = []
    for snippet in snippets:
        tokens = list(WORDS.finditer(snippet))
        for index, token in enumerate(tokens):
            word = token[0]
            code_like = any(c.isdigit() for c in word) or (word.isupper() and word.count("-") >= 2)
            if len(word) < 3 or not code_like:
                continue
            if word.isdigit() and len(word) < 5:
                continue
            codes.append(word)
            if index + 1 < len(tokens):
                following = tokens[index + 1]
                if following[0].isalpha() and snippet[token.end() : following.start()] == " - ":
                    named_codes.insert(0, f"{word}-{following[0]}")
            if index and tokens[index - 1][0].isalpha() and word[0].isalpha():
                previous = tokens[index - 1]
                if snippet[previous.end() : token.start()] == " ":
                    named_codes.append(f"{previous[0]} {word}")

    units = {"tb": 1000, "gb": 1, "g": 1, "mb": Decimal("0.001")}
    capacities = [
        format((Decimal(amount.replace(",", ".")) * units[unit.lower()]).normalize(), "f")
        for amount, unit in CAPACITY.findall(text)
    ]
    possible = {
        "brand": brand_candidates,
        "model_number": [*dict.fromkeys(codes[:10] + named_codes[:5] + codes[10:])],
        "capacity_gb": capacities,
    }
    options = {}
    for field, candidates in possible.items():
        values = {}
        for value in candidates:
            key = comparable(field, value)
            if key not in values:
                values[key] = value
            if len(values) == 15:
                break
        options[field] = {ABSENT: None}
        for value in values.values():
            label = f"{value} GB" if field == "capacity_gb" else value
            options[field][label] = value
    return options


QUESTION = {
    "correct": {
        "type": "noul",
        "instructions": "Is the proposed value the requested attribute of the product being sold?",
    }
}
SPECIFICATION = re.compile(
    r"(?:\d+(?:x\d+)*(?:gb|tb|mb|mm|cm|inch|inches|rpm|tpi|mbps|mhz|ghz|ports?|speed|bit|g|hz)"
    r"|f\d+|(?:gddr|ddr|hdmi|rtx|gtx|rx|sata|usb|dp)\d+|\d+x\d+(?:x\d+)*|\d{3,4})\Z"
)
GENERIC_BRAND = {
    "original",
    "genuine",
    "compatible",
    "cartridge",
    "access",
    "toner",
    "new",
    "network",
    "hard",
    "hdd",
    "ssd",
    "video",
    "vga",
    "lens",
    "the",
    "for",
    "includes",
    "available",
}


def _contains(text: str, value: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text, re.I) is not None


def _prior(product: ProductText, field: str, value: str, brands: set[str]) -> float:
    key = comparable(field, value)
    in_title = _contains(product.title, value)
    if field == "brand":
        declared = key == comparable(field, product.brand)
        if key in brands and in_title:
            return 1.0
        if in_title and re.match(rf"\s*{re.escape(value)}(?!\w)", product.title, re.I):
            return 0.85
        if in_title and declared:
            return 0.8
        if key in brands or declared:
            return 0.60
        return 0.25
    if field == "model_number":
        if value.isdigit() and len(value) >= 7:
            return 0.9 if in_title else 0.8
        if re.fullmatch(r"[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)+", value):
            return 0.95 if in_title else 0.85
        if len(key) >= 5 and any(c.isdigit() for c in value):
            return 0.8 if in_title else 0.65
        return 0.65 if in_title else 0.5
    return 0.9 if key >= 1 else 0.2


def _proposals(product: ProductText, brands: list[str]) -> dict[str, list[tuple[str, float]]]:
    known_brands = {comparable("brand", value) for value in brands}
    options = _candidates(product, brands)
    declared = comparable("brand", product.brand)
    proposals: dict[str, list[tuple[str, float]]] = {field: [] for field in options}
    for field, choices in options.items():
        for value in choices.values():
            if value is None:
                continue
            key = comparable(field, value)
            if field == "brand" and key not in known_brands and key != declared:
                if not value.isalpha() or key in GENERIC_BRAND or len(key) < 3:
                    continue
            if field == "brand" and not any(c.isalpha() for c in value):
                continue
            if field == "model_number" and (SPECIFICATION.fullmatch(key) or len(key) < 3):
                continue
            if field == "model_number" and " " in value:
                first, _, last = value.partition(" ")
                if not (first.istitle() and re.fullmatch(r"[A-Z]\d{2,}", last)):
                    continue
            proposals[field].append((value, _prior(product, field, value, known_brands)))
        proposals[field].sort(key=lambda pair: pair[1], reverse=True)
    return proposals


def _state(product: ProductText, field: str, value: str, prior: float) -> str:
    listing = (product.description or "")[:560]
    candidate = f"{value} GB" if field == "capacity_gb" else value
    return (
        f"Attribute: {field}. {INSTRUCTIONS[field]}\nProposed value: {candidate}\n"
        f"Evidence strength from source: {prior:.2f}\n"
        f"Title: {product.title}\nDeclared brand: {product.brand or ''}\nDescription: {listing}"
    )


def _score(agent, products: list[ProductText], brands: list[str]) -> list[dict]:
    states = []
    scores: list[dict] = []
    for product in products:
        hypotheses = _proposals(product, brands)
        scores.append(hypotheses)
        for field, options in hypotheses.items():
            states.extend(_state(product, field, value, prior) for value, prior in options)
    answers = (
        agent.predict_batch(states, QUESTION, batch_size=16, sort_by_length=True) if states else []
    )
    probabilities = iter(answer["answers"]["correct"]["noul"] for answer in answers)
    return [
        {
            field: [(value, next(probabilities), prior) for value, prior in options]
            for field, options in hypotheses.items()
        }
        for hypotheses in scores
    ]


def _rank(options: list[tuple[str, float, float]], weight: float) -> tuple[float, str | None]:
    if not options:
        return -1.0, None
    return max(
        ((weight * prob + (1 - weight) * prior, value) for value, prob, prior in options),
        key=lambda pair: pair[0],
    )


def _select(scored: dict, policy: dict) -> dict:
    result = {}
    for field, options in scored.items():
        score, value = _rank(options, policy[field]["laya_weight"])
        result[field] = value if score >= policy[field]["cutoff"] else None
    return result


class LayaEntityVerifier:
    def __init__(self, checkpoint: Path):
        import laya

        self.settings = json.loads(
            (checkpoint / "entity-verifier.json").read_text(encoding="utf-8")
        )
        self.agent = laya.load(str(checkpoint.resolve()), device="cpu", compile=False)

    def extract(self, product: ProductText) -> dict:
        return self.extract_many([product])[0]

    def extract_many(self, products: list[ProductText]) -> list[dict]:
        scored = _score(self.agent, products, self.settings["brands"])
        return [_select(item, self.settings["policy"]) for item in scored]
