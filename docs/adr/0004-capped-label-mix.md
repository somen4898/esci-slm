# Training label mix: capped (Exact 40 / Substitute 30 / Irrelevant 20 / Complement 10)

**In plain words:** we train on more of the rare labels than real life has, but not equal amounts, and we chose this mix on the practice exam (validation), not the final exam (test).

Natural data is 71% Exact and 2% Complement. Trained on it, the model never says Complement (F1 0). Fully balanced data (25% each) fixes that but makes the model call many real Exact products something else. Capped keeps the order of how common each label is and shrinks the gap.

All three were trained on Qwen3.5-2B with identical settings (2,000 examples, 500 steps, LR 1e-5; ADR-0003) and **selected on a 2,000-row validation sample** (`EVAL_SPLIT=val`), so the test split played no part in the choice:

| Mix | Val accuracy | Val macro-F1 | Test macro-F1 (recorded, not used to choose) |
|---|---|---|---|
| Natural | 72% | 0.40 | 0.39 |
| Balanced | 54% | 0.40 | 0.39 |
| **Capped** | 66% | **0.47** | 0.44 |

## Consequences

Capped trades accuracy for macro-F1: it is right less often overall (66% vs 72% on val) but much better on Substitute and Complement. That's the right trade for our headline metric. If a deployment cared mostly about Exact matches, natural would be the better choice. The 40/30/20/10 shares were picked by hand as a midpoint and not tuned further.
