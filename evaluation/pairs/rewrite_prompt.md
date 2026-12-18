# Rewrite prompt: write a seller-style name for a catalog product

You receive catalog products as `product_id | style | name | brand | category`. For each, write one
new product name the way a different seller might list **the same sellable item**, in the given
style:

- `word_order`: reorder the words (for example move the brand or the product type), keep every
  token that identifies the item.
- `abbreviation`: abbreviate or contract words a seller would plausibly shorten ("Professional" to
  "Pro", "Stainless Steel" to "SS", "inch" to "in", "Wireless" to "Wrls"), or expand an
  abbreviation already present.
- `portuguese`: translate the name to Brazilian Portuguese as a Brazilian seller would list it.
  Keep brand names, model names and numbers unchanged.

Rules: never change a model, size, capacity, count, gender or variant; never add a word that
names a different item. The rewrite must differ from the original name after lowercasing.

Output one JSON object per line:
`{"product_id": <id>, "style": "<style>", "name": "<rewritten name>"}`.
