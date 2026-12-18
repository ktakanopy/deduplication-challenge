import json
from collections.abc import Sequence
from pathlib import Path

from catalog.matching.normalization import VariantEvidence, normalized_brand, variant_evidence
from catalog.models import CandidateScore, CatalogProduct, ProductText

SERIALIZER_VERSION = 2
TEXT_ONLY_SERIALIZER_VERSION = 3
QUESTION = {
    "same_variant": {
        "type": "noul",
        "instructions": "Do these offers describe the same sellable product variant?",
    }
}


def _short_text(value: str | None, limit: int) -> str:
    return " ".join((value or "").split())[:limit]


def _identity_fields(evidence: VariantEvidence, brand: str) -> str:
    dimensions = "x".join(evidence.dimensions_mm or ())
    return (
        f"model={_short_text(evidence.model, 48)}; capacity_gb={evidence.capacity_gb or ''}; "
        f"dimensions_mm={dimensions}; pack_count={evidence.pack_count or ''}; brand={brand}"
    )


def _agreement(left: str | None, right: str | None) -> str:
    if not left or not right:
        return "unknown"
    return "match" if left == right else "different"


def identity_prefix(
    offer: ProductText, candidate: ProductText, *, version: int = SERIALIZER_VERSION
) -> str:
    if version == TEXT_ONLY_SERIALIZER_VERSION:
        return ""
    legacy = version == 1
    left = variant_evidence(offer, legacy=legacy)
    right = variant_evidence(candidate, legacy=legacy)
    left_brand = _short_text(offer.brand if legacy else normalized_brand(offer), 36)
    right_brand = _short_text(candidate.brand if legacy else normalized_brand(candidate), 36)
    prefix = (
        f"Offer {_identity_fields(left, left_brand)}\n"
        f"Candidate {_identity_fields(right, right_brand)}"
    )
    if legacy:
        return prefix
    return (
        f"{prefix}\nField agreement: model={_agreement(left.model, right.model)}; "
        f"brand={_agreement(left_brand, right_brand)}; "
        f"capacity={_agreement(left.capacity_gb, right.capacity_gb)}"
    )


def serialize_pair(
    offer: ProductText, candidate: ProductText, *, version: int = SERIALIZER_VERSION
) -> str:
    prefix = identity_prefix(offer, candidate, version=version)
    return (f"{prefix}\n" if prefix else "") + "\n".join(
        (
            f"Offer title: {_short_text(offer.title, 150)}",
            f"Candidate title: {_short_text(candidate.title, 150)}",
            f"Offer description: {_short_text(offer.description, 160)}",
            f"Candidate description: {_short_text(candidate.description, 160)}",
        )
    )


class LayaScorer:
    def __init__(self, artifact: Path, *, batch_size: int = 16, device: str | None = None):
        import laya

        if not (artifact / "model.safetensors").is_file():
            raise ValueError("Laya artifact must contain model.safetensors")
        self.serializer_version = SERIALIZER_VERSION
        manifest = artifact / "catalog-training.json"
        if manifest.is_file():
            settings = json.loads(manifest.read_text(encoding="utf-8"))
            self.serializer_version = settings.get("serializer_version")
            if (
                self.serializer_version not in (1, SERIALIZER_VERSION, TEXT_ONLY_SERIALIZER_VERSION)
                or settings.get("questions") != QUESTION
            ):
                raise ValueError("Laya artifact uses a different catalog serializer or question")
        self.agent = laya.load(str(artifact.resolve()), device=device, compile=False)
        self.batch_size = batch_size
        self.device = self.agent.device.type

    def probabilities(self, pairs: Sequence[tuple[ProductText, ProductText]]) -> list[float]:
        if not pairs:
            return []
        states = [
            serialize_pair(left, right, version=self.serializer_version) for left, right in pairs
        ]
        predictions = self.agent.predict_batch(
            states, QUESTION, batch_size=self.batch_size, sort_by_length=True
        )
        if len(predictions) != len(pairs):
            raise ValueError("Laya returned the wrong number of pair predictions")
        return [float(prediction["answers"]["same_variant"]["noul"]) for prediction in predictions]

    def score_pairs(
        self, offer: ProductText, candidates: Sequence[CatalogProduct]
    ) -> list[CandidateScore]:
        probabilities = self.probabilities([(offer, candidate) for candidate in candidates])
        return [
            CandidateScore(candidate.id, score)
            for candidate, score in zip(candidates, probabilities, strict=True)
        ]
