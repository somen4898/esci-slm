# Data: English large version, official test split, title + brand only

**In plain words:** we use Amazon's English data and keep Amazon's own test set aside as the final exam. We carve a practice exam (validation set) out of the training data by whole queries, and we show the model only the product's title and brand.

- **Scope:** the large version of ESCI (the official 4-class task), `us` locale only: 1,818,825 judgements and 97,345 queries. English keeps the comparison with published results simple. Spanish and Japanese can come later.
- **Split:** the official `test` split is the final exam and is never used for training, few-shot examples or prompt tuning. Validation is 10% of the training *queries*, not rows, chosen with a fixed seed. If rows were split instead, the same query could sit on both sides and the model would be marked on searches it had already seen.
- **Leak fix:** the official split puts query 79706 ("piano") in both train (3 rows) and test (31 rows). We drop its train rows. `tests/test_esci.py` covers this.
- **Input:** query, product title and brand (brand is omitted when missing: 83,450 rows). Descriptions and bullet points are left out because they make prompts several times longer, which slows training and raises API cost. Revisit if error analysis shows the model lacks information.

## Consequences

The labels are imbalanced, with Exact at 65.1% of the full test split and Complement at 2.6% (our 1,995-row exam sample: 71% and 1.9%). A model that always answers "Exact" scores that share as accuracy and learns nothing, so **macro-F1** (the average of per-label F1, which weights every label equally) is the headline metric and accuracy is secondary. Humans agreed with the gold labels only 91% of the time, and most disagreements were Substitute vs Irrelevant (ESCI paper, section 2.2). Don't expect anything near 100%.
