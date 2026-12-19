# Next steps

What I would do after this version. The problems behind these items are in the
[limitations](models.md#limitations).

- **Check the labels:** fill the 52-pair audit.
- **Define what "the same product" is, with the catalog's owner.** Today the rule comes from the labelling prompt:
  another capacity, size or count is another product, so "Galaxy S23 512GB" and "Galaxy S23 1TB" are two products.
  Colour has no rule. And when the catalog name has no capacity ("Smartphone Galaxy S23"), an entry with one is
  created as a new product ([details](ambiguities.md#is-it-the-same-product)). A marketplace usually keeps one
  product with variants: a "Galaxy S23" with 512 GB and 1 TB, in each colour. The catalog would then need a variant
  table, and the importer would link a seller to the variant, comparing the variant fields (capacity, colour,
  size) one by one instead of guessing them from the name.
- **Send doubtful cases to a person:** today the importer always decides. Each model has one limit, so a doubtful
  score becomes a duplicate; an entry whose name belongs to two products becomes a new one; and a seller Id already linked to
  another product is reported as `INVALID`. A `NEEDS_REVIEW` status would hold these cases: a second, lower limit
  for the scores in between, a review screen, and the person's answers coming back as labels. What is missing
  first is the price of a review, so the cost rule can choose the second limit. On the current data, with a
  review priced at a half or a whole duplicate, the cheapest choice was no review band at all.
- **Choose Laya's limit in a steadier way:** today the limit is the cheapest score on the 500 valid entries.
  Laya's scores are squeezed between 0.94 and 0.96 (its training targets are 0.95 and 0.05), so the cheapest point
  moves with chance: 0.9421 gives 10 wrong links and 0.9423 gives 8, and many right products score just below it.
  Instead: calibrate the scores on valid (an isotonic regression turns a score into the real chance that the best
  candidate is right), then link when that chance is above 5/6, which is where a wrong link (cost 5) and a
  duplicate (cost 1) cost the same. Map that point back to a raw score, so the importer does not change, and show
  its interval by bootstrap. Later: require a gap between the best and the second candidate, which targets
  sibling products, and try a smaller label smoothing to widen the scores
  ([the limit today](training.md#5-choosing-the-limits)).
- **Two rules for the model's links:** numbers must agree, and a brand conflict blocks the link.
- **Keep SQL injection out as the code grows:** move the SQL to an ORM, such as SQLAlchemy. The
  supplied file has an entry that looks like an injection test:

  ```json
  {"Name": "Security Test Product", "Brand": "TestBrand'; SELECT 1; --"}
  ```

  If the code pasted this brand into a command, the `'` would close the text and `SELECT 1` would
  run as a second command. A real attack could use `DROP TABLE Product` instead. Today it is stored
  as plain text, because every seller value is sent as a parameter (`?`), and
  [a test](../tests/test_ingest.py) checks it. An ORM uses the same parameters, but by default, so a new
  query is less likely to forget them. A length limit on each field would also help.
- **Migrate once, not at every import:** today every import calls the migration
  ([`db.py`, line 47](../src/catalog/db.py#L47)), so the supplied catalog works with one command. In
  production I would move it to its own step, such as a `catalog migrate` command or a migrations tool like
  Alembic, run once per database and recorded with a version number. The import would then only check that the
  schema is current. The importer would no longer need the right to change tables, and an import would never
  rebuild a table by surprise.
- **Clean the seller's fields:** trim spaces around the seller name and the Id, so `"MegaStore "` and
  `"MegaStore"` are one seller; accept numeric Ids as text; and make a name with no letter or digit, such as
  `'''`, `INVALID`. The supplied file has none of these cases.
- **Number words:** turn "doze" and "twelve" into "12" before comparing.
- **Doubtful cases only:** an LLM judge or a translation step for the scores near the limit.
- **Richer products:** complete catalog products with seller data, after a review.

## Scaling

Finding candidates is the first thing that breaks: its time grows with the catalog, while deciding always reads 5
products ([measurements](models.md#which-one-to-use)). At the same rate, one million products would take about
18 seconds per entry with LaBSE. That is an estimate, not a measurement.

In the order I would do it:

1. **Keep the exact name first.** It costs almost nothing, and settled 266 of the 269 supplied entries.
2. **Use a vector index for LaBSE,** such as FAISS or pgvector, so that a search does not read every product.
3. **Save the product vectors.** Now every import computes them all again: 0.4 seconds for 975 products, 4.5 for
   9,750.
4. **Send many entries to Laya at once, on a GPU.** Now each entry goes alone.
5. **Move from SQLite to PostgreSQL** when several imports must run at the same time. Now one file is one
   transaction.
6. **Add a review range.** With millions of entries, even few errors are many, so doubtful ones should go to a
   person (see the first item).

For the light option, SQLite's own text index, FTS5, can replace the TF-IDF scan. In a quick test it was more than 10
times faster, with the same links. It still misses translations, and Splink still links similar products wrongly, so
at scale it would make more mistakes, faster.
