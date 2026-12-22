# Baselines: Sonnet via subscription agents, ModernBERT on the same label mix

**In plain words:** we compared the fine-tune with two other models. One is a frontier model labelling the exam without training. The other is a small, fast classifier trained on the same kind of data. We set both up so the comparison stays fair and free.

## Frontier: Claude Sonnet 5.5, blind-labelled by subscription agents

The owner declined paid API calls. Instead, five Sonnet agents each labelled about 400 exam rows from label-free files: query, title and brand, with the same E/S/C/I definitions as `esci.SYSTEM`. They wrote `id<TAB>label` files to `results/llm_labels/sonnet/`, and `baseline.py` scores that folder like any model.

- Rejected, **the API with this repo's exact prompt**: it costs money per call and needs an API key.
- **Sonnet, not Opus**: the owner's choice for the subscription baseline. The agents got the definitions word for word, and were told not to open other files or label by script.
- Consequence: there is no per-request latency for Sonnet, and the cost is an estimate from list prices.

## Encoder: ModernBERT-base cross-encoder

A **cross-encoder** reads the query and product together and outputs four scores, one per label. It's the classic cheap answer to this task. We used ModernBERT-base (149M parameters, Apache-2.0): 2 epochs, LR 3e-5, batch 32, max 128 tokens. These are standard fine-tuning settings, not tuned.

| Training data | Test macro-F1 | Note |
|---|---|---|
| 2k natural | 0.21 | Collapsed to always "Exact" |
| 20k natural | 0.36 | |
| **20k capped** | **0.46** | Same mix as the selected LLM (ADR-0004) |

The first two runs used the natural mix, which isn't a fair comparison, because the LLM's gains came mostly from the capped mix. The capped mix for the encoder was copied from the LLM's validation-based choice, not picked from these test scores.

## Consequences

With enough data and the same label mix, a 149M-parameter encoder matches the 2B fine-tune (0.46 against 0.44 for 2k and 0.47 for 8k) and trains in 22 minutes. The LLM's advantage is data efficiency: it gets there from 2k examples, where the encoder collapsed. When labelled data is plentiful, the encoder is the cheaper choice to deploy.
