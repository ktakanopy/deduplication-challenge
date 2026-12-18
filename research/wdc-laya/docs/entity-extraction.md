# Laya entity extraction

Laya extracts the brand, model or manufacturer part number, and capacity in GB from each offer
and catalog product. WDC-PAVE is the reference dataset for training and evaluating the extractor.
Splink uses the extracted fields when scoring pairs.

## Dataset and optimization

WDC-PAVE provides titles, descriptions, product groups, and human-annotated attribute values.
The published development file contains 1,066 offers and the test file contains 354. The PAVE
experiment used 842 offers for training and 212 for validation after excluding 12 development
offers during overlap checks. The test split retains the publisher's 354 offers.
[Dataset](https://webdatacommons.org/structureddata/wdc-pave/) · [Pinned source files](https://github.com/wbsg-uni-mannheim/wdc-pave/tree/66a4cfd75087353d05471ae452a1a4a1fc9075af/data/processed_datasets/wdc_with_all_attributes)

1. Candidate rules propose values from the title, description, and declared brand. They use a
   brand vocabulary from training, filter common specification tokens out of model candidates,
   and convert capacity units to GB.
2. Laya verifies each proposed value in context. The PAVE experiment started from the multilingual
   base model and updated the encoder and head for one epoch on 1,638 binary questions. It used
   soft cross-entropy, an effective batch size of 32, and learning rates of `2.5e-5` for the
   encoder and `1e-4` for the head.
3. Validation chooses the model weight and minimum score for each field by maximizing F1 on
   labeled values. The extractor returns `null` when no candidate qualifies.
   [Runtime extractor](../catalog_matching/laya.py) · [Selection policy](../training/entities/verifier.py)

## Held-out extraction results

Both methods used the same candidate lists on the PAVE test. A listing counts as an exact match
when every annotated field on it is correct.

| Metric | Candidate rules | PAVE-trained Laya |
| --- | ---: | ---: |
| All annotated fields correct | 63.8% (226/354) | 72.9% (258/354) |
| Brand | 87.3% | 87.3% |
| Model or part number | 70.6% | 79.9% |
| Capacity on 61 annotated offers | 93.4% | 96.7% |

Candidate coverage limits what verification can recover. In the training run, 92.7% of brand
and model negatives proposed values absent from the listing, so relatively few questions
required choosing between plausible values found in the same text.

## Use the PAVE checkpoint

Place the PAVE-trained weights, tokenizer, model configuration, and `entity-verifier.json` in
`artifacts/laya-entity-pave-full/checkpoint`. The verifier configuration provides the brand
vocabulary and selected field policy.

```bash
uv sync --locked --python 3.13 --extra laya --extra splink
uv run --no-sync python - <<'PY'
from pathlib import Path

from catalog.matching.laya import LayaEntityVerifier
from catalog.models import ProductText

extractor = LayaEntityVerifier(Path("artifacts/laya-entity-pave-full/checkpoint"))
print(extractor.extract(ProductText(title="Samsung 870 EVO 1 TB SSD MZ-77E1T0B/AM")))
PY
```

Ingestion batches verification and caches extracted values by title, brand, and description for
reuse across scored pairs. Pass this checkpoint when fitting Splink, validating its linking
policy, and running ingestion. [Feature cache](../catalog_matching/splink.py) · [Fit and validate Splink](../README.md)
