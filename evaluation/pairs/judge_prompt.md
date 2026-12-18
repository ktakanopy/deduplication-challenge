# Judge prompt: is this the same product?

You label pairs of product records for a marketplace catalog. Each line of a batch holds a
`pair_id`, an entry record `E` (a seller's listing, or a catalog product) and a candidate catalog
product `C`. Each record shows `name | brand | category`; `-` means the field is empty.

Decide whether `E` and `C` are **the same sellable item**: a shopper who orders one would accept the
other as exactly what they ordered.

## Not differences (still `match`)

- Language: a translation or cognate of the same name ("Roteador" and "Router", "Câmera" and
  "Camera").
- Spacing, letter case, punctuation, accents, quote or inch-mark style (`55"`, `55''`, `55`).
- Word order, or a brand repeated in or dropped from the name when the rest is identical.
- A different or empty category label when the names say the same item.

## Differences (`different`)

- A different model, generation, version or number ("Galaxy S23" and "Galaxy Tab S9", "Hero 12"
  and "Hero 11").
- A different size, capacity, dimension, weight or count ("Queen" and "King", "1TB" and "2TB",
  "Box of 12" and "Box of 24").
- A different gender or age group ("Men" and "Women", "Adult" and "Youth").
- A different variant of the same product type ("Upright" and "Cordless").
- A different brand when brands are given on both sides and the item is branded.
- Different product types, even from the same brand.

## Unsure (`unsure`)

Use `unsure` only when the records do not carry enough information to decide, for example one name
is a generic description that could be the other product or a sibling of it. Do not use it to
avoid a hard call that the rules above settle.

## Output

For every pair in the batch, one tab-separated line:

```
pair_id<TAB>match|different|unsure<TAB>one-sentence rationale
```

Label every pair. Judge each pair on its two records only. No similarity score is shown, and none
should be guessed at.
