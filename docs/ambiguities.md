# Ambiguities and decisions

The challenge leaves some points open on purpose. This page lists each one, an example from the supplied
files (269 seller entries, 975 catalog products), what I decided, and what I rejected.

Two assumptions guide every decision (the full list is in [assumptions.md](assumptions.md)):

- **A wrong link is worse than a duplicate.** A duplicate can be merged later. A wrong link shows a
  seller under a product they do not sell, and is hard to notice.
- **The catalog belongs to the marketplace.** Sellers add links and new products. They do not edit
  products that already exist.

## Is it the same product?

| Question | Example | Decision | Rejected |
| --- | --- | --- | --- |
| Is it the same name if the spelling differs a little? | `Tablet iPad Pro 12.9''` and `Tablet iPad Pro 12.9"` | Yes. Ignore accents, letter case, quote marks and extra spaces. This settles 266 of the 269 entries | Comparing the raw text: 64 of those 266 would become duplicates |
| What about names in Portuguese? | "Roteador WiFi 6 TP-Link" and "Router WiFi 6 TP-Link" | A trained model scores the nearest products. It links both cases in the file. The default models, `labse` and `laya`, also find many translations that look nothing like the English name, but not all ([experiments](training.md)) | A translation service or an LLM during the import: a network dependency for 2 entries |
| Does a different brand mean a different product? | "Levi's" and "Levis"; 119 catalog products have no brand | Compare brands without punctuation. A missing brand is unknown, not different. Two different brands are not an exact match | Requiring equal brands: "Levi's" would be duplicated |
| Does a different category? | "Photo" and "Photography" | Not by itself. The exact step ignores it; the model uses it as one signal | Requiring equal categories: this entry would be duplicated |
| Is another capacity, size or colour the same product? | "Galaxy S23 512GB" and "Galaxy S23 1TB"; the catalog has only "Smartphone Galaxy S23", with no capacity | Another capacity, size or count is another product: the rule the labels follow ([judge prompt](../evaluation/pairs/judge_prompt.md)). When only one side has a capacity, the importer cannot tell which one the catalog means, so it creates a product: "Smartphone Galaxy S23 512GB" gets 0.916 with `laya` and 0.147 with `splink`, both below their limit. Colour has no rule yet: "Smartphone Galaxy S23 Azul" is also created (0.913 and 0.841) | Treating variants as one product: a seller of the 1 TB phone would be shown under the 512 GB one. Product and variant records are a [next step](next-steps.md) |
| What if the importer is not sure? | With `splink`, "Apple iPhone 15 Pro" scores 0.84 (my example; the file has none) | Each model has one limit, set high: below it, a product is created. A duplicate can be merged later; a wrong link is hard to notice. Sending doubtful scores to a person is a [next step](next-steps.md) | Always linking to the best candidate: it risks a wrong link |

## What identifies a seller's entry?

| Question | Example | Decision | Rejected |
| --- | --- | --- | --- |
| The `Id` is text, but the column is `INTEGER` | `uddd0000-eeee-4111-ffff-aaaa22223333`, not even a valid UUID | Change the column to `TEXT` and store the Id as received. It is the seller's own key | Generating integers loses that key; refusing the 3 malformed Ids drops valid products |
| Two sellers use the same Id (13 Ids) | GardenStore's "Curtain Rod Adjustable" and SportsHub's "Bookshelf 5-Shelf" | Unrelated. Both are linked, because an Id only has meaning inside one seller | An Id unique across all sellers: it would refuse 13 valid entries |
| One seller repeats an Id, same product (1 Id) | GardenStore sends "Câmera Canon EOS R6", then "Camera Canon EOS R6" | `ALREADY_LINKED`, no second row | Adding a second row for the same listing |
| One seller repeats an Id, different product | Not in the file | `INVALID`, nothing is written: the entries contradict each other, and the stored link stays | Letting the last one win: it would silently move a link |
| One seller lists a product under two Ids (11 cases) | OfficeSupply sends "Basketball Spalding Official" twice | One product, two link rows: the seller has two listings | One row per seller and product: one Id would be lost |
| The `Id` is a number in the JSON | `123` instead of `"123"`; the supplied file has only text Ids | `INVALID`: the entry is not imported | Turning it into text: there is no single way to write a number (`123`, `00123`, `1.0`), so two different Ids could become one |
| A seller name or Id has extra spaces | `"MegaStore "` and `"MegaStore"`; not in the supplied file | Kept as sent, so they are two sellers | Trimming them silently. Trimming on purpose, for every entry, is a [next step](next-steps.md) |

## What may be written?

| Question | Example | Decision | Rejected |
| --- | --- | --- | --- |
| Can a seller change an existing product? | "Levi's" links to a product with brand "Levis" | No. Existing `Product` rows are never modified | Taking the seller's values: one spelling would change the product for everyone |
| Is the odd-looking brand an attack? | "Security Test Product", brand `TestBrand'; SELECT 1; --` | Store it as ordinary text. Every SQL statement uses parameters, so it cannot run. It is the only new product in the file | Refusing suspicious text: real names contain quotes too |
| What if the same file is imported again? | The second run reports 269 `ALREADY_LINKED` | Seller name plus seller Id is unique in the database, so nothing changes | Checking only in the code: another program could still write duplicates |

The resulting tables are in [data-model.md](data-model.md), and the matching steps in
[models.md](models.md).
