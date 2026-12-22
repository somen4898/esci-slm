# Training label mix: capped (Exact 40 / Substitute 30 / Irrelevant 20 / Complement 10)

**In plain words:** we train on more of the rare labels than real life has, but not equal amounts, and we chose this mix on the practice exam (validation), not the final exam (test).

Natural data is 71% Exact and 2% Complement. Trained on it, the model never says Complement (F1 0). Fully balanced data (25% each) fixes that but makes the model call many real Exact products something else. Capped keeps the order of how common each label is and shrinks the gap.

All three were trained on Qwen3.5-2B with identical settings (2,000 examples, 500 steps, LR 1e-5; ADR-0003) and **selected on a 1,991-row validation sample** (`EVAL_SPLIT=val`), so the test split played no part in the choice:

| Mix | Val accuracy | Val macro-F1 | Test macro-F1 (recorded, not used to choose) |
|---|---|---|---|
| Natural | 72% | 0.40 | 0.39 |
| Balanced | 54% | 0.40 | 0.39 |
| **Capped** | 66% | **0.47** | 0.44 |

## Consequences

Capped trades accuracy for macro-F1: it is right less often overall (66% vs 72% on val) but much better on Substitute and Complement. That's the right trade for our headline metric. If a deployment cared mostly about Exact matches, natural would be the better choice. The 40/30/20/10 shares were picked by hand as a midpoint and not tuned further.

## Data size: 2k vs 8k (same capped mix)

**In plain words:** four times more training data didn't help on the practice exam, so the selected model stays the 2k one.

| Training examples | Steps | Val macro-F1 | Test macro-F1 (recorded, not used to choose) |
|---|---|---|---|
| **2,000** | 500 | **0.468** | 0.439 |
| 8,000 | 2,000 | 0.460 | 0.473 |

The two are tied on validation, and the 2k model is cheaper to train (about 50 min against 3 h, from checkpoint timestamps), so it is the **selected model**. The 8k run's higher test score is reported, but picking it because of that score would be tuning on the test set. The gap between the two on either split is smaller than the noise of a 109-query exam (see the bootstrap in `results/ERRORS.md`).
