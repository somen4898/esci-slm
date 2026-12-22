# esci-slm

**Can a small open model, fine-tuned on a laptop, judge ecommerce search relevance as well as a frontier model, for less money and less waiting?**

The task: given a shopper's search and a product, label the pair **Exact**, **Substitute**, **Complement** or **Irrelevant** ([Amazon ESCI](https://github.com/amazon-science/esci-data)). Every model takes the same held-out exam: 1,995 query–product pairs (109 queries) from ESCI's official test split, which no model saw during training or tuning.

## Results in one screen

| Model | Where it runs | Macro-F1 | Accuracy | p50 latency | Cost per 1M judgements |
|---|---|---|---|---|---|
| Claude Sonnet 5.5, prompted | Anthropic API | **0.52** | 66% | not measured | ~$330 (~$165 with Batch API), estimate |
| Qwen3.5-2B + LoRA, 8k capped | M3 Pro laptop | 0.47 | 64% | **186 ms** | ~$0 beyond the laptop |
| ModernBERT-base encoder, 20k capped | M3 Pro laptop | 0.46 | 65% | 8–32 ms per row, batched* | ~$0 |
| **Qwen3.5-2B + LoRA, 2k capped** (selected on validation) | M3 Pro laptop | **0.44** | 60% | not timed (same model as 8k) | ~$0 |
| Qwen3.5-2B, untuned | M3 Pro laptop | 0.29 | 41% | | |
| Always answer "Exact" | | 0.21 | 71% | | |

\* Measured once per run, as batch scoring time per row; the two runs gave 8 and 32 ms.

![macro-F1 by model](results/macro_f1.png)

- **Fine-tuning works:** LoRA lifts the 2B model from 0.29 to 0.44 macro-F1 with 2,000 examples and 50 minutes of training on a laptop. That's the model picked on validation.
- **Sonnet is still better, but not by much.** It leads the selected fine-tune by +0.08, with a 95% interval of 0.00 to +0.14, so the gap is just about detectable on this exam. Training on 8,000 examples (0.47), or a ModernBERT encoder on 20,000 (0.46), brings the gap within the noise ([how we checked](#is-the-gap-real)).
- **The local models cost nothing per call:** 186 ms per single request for the 2B, milliseconds per row for the encoder. Sonnet costs roughly $330 per million judgements at list price.
- **The surprise: the cheap encoder keeps up.** A 149M-parameter classifier trained for 22 minutes on the same label mix matches the 2B LLM. The LLM's edge is needing less data: with 2,000 examples the encoder collapsed to always answering "Exact".
- Sonnet has the higher F1 on every label. The fine-tune gets more of Amazon's Exact rows right, because Sonnet is stricter about calling something Exact (below).

Full table: [results/RESULTS.md](results/RESULTS.md). Error analysis: [results/ERRORS.md](results/ERRORS.md).

### Glossary for the table

- **Macro-F1**: the F1 score (balance of "how often right when you say X" and "how many X's you found") averaged over the four labels equally. It is the headline because the labels are lopsided: 71% of exam rows are Exact, so a model that always says Exact gets 71% accuracy and learns nothing.
- **LoRA**: instead of changing all 2 billion numbers in the model, train a small add-on (a few million numbers) that nudges its answers. The add-on is the "adapter".
- **Capped mix**: training data with more rare labels than real life (Exact 40 / Substitute 30 / Irrelevant 20 / Complement 10 instead of roughly 71 / 19 / 8 / 2).
- **p50 / p95 latency**: the time a single request takes for the typical request / the slowest 1 in 20.

## How it works

```mermaid
flowchart LR
    A[(ESCI data<br/>1.8M English rows)] --> B[esci.split<br/>by query: train / val / test]
    B -- train --> C[prepare.py<br/>capped label mix]
    C --> D[mlx-lm LoRA<br/>Qwen3.5-2B 4-bit]
    B -- train --> E[encoder.py<br/>ModernBERT]
    B -- val sample --> F[baseline.py EVAL_SPLIT=val<br/>choose settings here]
    B -- test sample<br/>1,995 rows --> G[baseline.py<br/>score once, never tune]
    D --> F
    D --> G
    E --> G
    H[Sonnet 5.5<br/>blind labels] --> G
    G --> I[report.py<br/>RESULTS.md + chart]
    G --> J[errors.py<br/>confusion + gap intervals]
    D --> K[latency.py<br/>p50 / p95]
```

1. **Split by query, not by row.** All products for one search stay in one split, so the model can't memorise a query in training and meet it again in the exam. One query ("piano") appears in both of ESCI's official splits, and we drop it from training ([ADR-0002](docs/adr/0002-data-scope-and-split.md)). A guard test fails if any test query appears in a training file.
2. **Choose on validation, report on test.** Every setting (label mix, data size) was picked on a separate validation sample. The test score is written down, never used to choose ([ADR-0004](docs/adr/0004-capped-label-mix.md)).
3. **Fine-tune with LoRA on the Mac** using mlx-lm. The model sees an instruction, the query and the product title and brand, and learns to answer with one word.
4. **Score everything the same way**: same exam rows, same answer parsing, and an answer that isn't one of the four labels counts as wrong.

## Cost and latency

Single requests on an M3 Pro (18 GB), 100 timed requests after 5 warm-ups (`latency.py`):

| Model | p50 | p95 |
|---|---|---|
| Qwen3.5-0.8B + LoRA | 86 ms | 183 ms |
| Qwen3.5-2B + LoRA | 186 ms | 237 ms |

In batches, the 2B model labels the whole 1,995-row exam in 287 s, about 7 rows per second. A million judgements would take about 40 hours on this laptop.

**Sonnet cost estimate:** each judgement is about 150 input tokens (instruction plus product) and about 3 output tokens. At [list price](https://www.anthropic.com/pricing) ($2 per million input tokens and $10 per million output tokens), that's about $0.00033 per judgement, or about **$330 per million**. The Batch API halves that. This assumes thinking is switched off, since thinking tokens are billed as output. It's an estimate: token counts come from Qwen's tokenizer, not Claude's.

**Not measured:** the 2k fine-tune's latency (it's the same model size as the 8k one), and Sonnet's latency. Its labels came from Claude agents on a subscription working through files of rows, not from one API call per row, so no fair timing exists. To keep the project free, we made no paid API calls. Serving the fine-tune on a GPU server (vLLM) was also out of scope.

## What the errors look like

Rows are Amazon's label and columns are the model's answer. Fine-tune = 2B, 8k capped ([all models: results/ERRORS.md](results/ERRORS.md)):

| Amazon says ↓ / model says → | Sonnet: E | S | C | I | Fine-tune: E | S | C | I |
|---|---|---|---|---|---|---|---|---|
| **Exact** (1,416) | 940 | **388** | 43 | 45 | 980 | 247 | 77 | 112 |
| **Substitute** (371) | 47 | **233** | 11 | 80 | 103 | 178 | 22 | 68 |
| **Complement** (38) | 2 | 5 | 16 | 15 | 10 | 1 | 18 | 9 |
| **Irrelevant** (170) | 8 | 36 | 7 | **119** | 19 | 30 | 11 | 110 |

- **Sonnet is stricter than Amazon's labellers.** It calls 388 of Amazon's Exact pairs a Substitute: a product that misses one detail of the query, which the labellers let through. Our likely explanation is that the fine-tune picked up the labellers' leniency from its training data, but we haven't tested that.
- **The fine-tune over-uses Complement.** It answers Complement 128 times when only 38 rows are Complement. The capped mix showed it Complement 10% of the time, five times its real share. That's the price of finding Complements at all: trained on the natural mix, it never says Complement.
- **The gold labels are noisy.** In the ESCI paper (section 2.2), humans agreed with the gold labels only 91% of the time. Some exam rows are simply wrong: "kids yoga mat" paired with a product titled "Times Highlighted | Hebrew Israel Heritage…" is labelled Exact.

### Is the gap real?

The exam has only 109 queries, so a few lucky queries can move the score. `errors.py` re-draws the exam 1,000 times by sampling whole queries with replacement, and reports the middle 95% of the score gaps (a **bootstrap**):

| Comparison | Gap | 95% interval | Verdict |
|---|---|---|---|
| Sonnet − 2B fine-tune, 2k capped (selected) | +0.08 | 0.00 to +0.14 | Borderline: Sonnet probably better |
| Sonnet − 2B fine-tune, 8k capped | +0.04 | −0.03 to +0.10 | Can't tell apart |
| Sonnet − ModernBERT, 20k capped | +0.05 | −0.01 to +0.11 | Can't tell apart |
| Sonnet − always "Exact" | +0.31 | +0.21 to +0.38 | Real |

## What we learned

1. **Read your library's defaults.** mlx-lm multiplies LoRA updates by 20, so the usual learning rate of 1e-4 made the model collapse to one constant answer in every early run. Lowering it to 1e-5 fixed it ([ADR-0003](docs/adr/0003-training-setup-on-mlx.md)).
2. **Training loss doesn't tell you if the model is learning the task.** The loss looked fine on runs that had collapsed. `probe.py` caught them: it measures whether the model's label probabilities change from one input to the next. If they don't, the model has stopped reading the input.
3. **The label mix mattered more than data size.** On validation, capped beat natural, 0.47 to 0.40. Four times more data (8k vs 2k) moved validation from 0.47 to 0.46, which is no gain. So the 2k model stays the selected one, even though 8k scored higher on test ([ADR-0004](docs/adr/0004-capped-label-mix.md)).
4. **Accuracy misleads on lopsided labels.** "Always Exact" scores 71% accuracy, higher than any real model, with 0.21 macro-F1.
5. **Imbalance hurts the encoder too, and fixing it closes the gap.** On the natural mix, ModernBERT scored 0.21 with 2k examples (always "Exact") and 0.36 with 20k. On the capped mix with 20k examples it scored 0.46 ([ADR-0005](docs/adr/0005-baselines.md)).
6. **It's easy to tune on the test set by accident.** We nearly picked the label mix by its test score, caught it, and added validation scoring (`EVAL_SPLIT=val`). The final code review found two more leaks: the learning-rate decision and `probe.py` had both used test rows. Both were re-run on validation and reached the same conclusions (0.33 against 0.09 on validation).
7. **Unified memory means one heavy job at a time.** On a Mac, the CPU and GPU share memory. A data-loading script running next to the encoder's training pushed it out of GPU memory.

## Limitations

- **One seed per run.** Differences under ~0.05 macro-F1 are within noise (see the bootstrap above).
- **English only.** Inputs are title and brand only, no product description.
- The Sonnet baseline was blind-labelled by Claude agents working through files of rows, with the label definitions word for word but not this repo's exact chat format ([ADR-0005](docs/adr/0005-baselines.md)).
- The encoder's settings were standard defaults, not tuned, and it was scored on test only.
- Only Qwen3.5 was fine-tuned, so the result may be a Qwen quirk ([ADR-0001](docs/adr/0001-base-model-qwen3.5-2b.md)).
- The 40/30/20/10 shares were picked by hand and never tuned.

## Reproduce

Requires an Apple Silicon Mac (for mlx) and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
mkdir -p data && cd data && for f in examples products; do curl -fLO "https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/shopping_queries_dataset_$f.parquet"; done; cd ..
uv run pytest                                            # 14 tests: split, leak guard, parsing, metrics, bootstrap, report

uv run python prepare.py 8000 capped                     # -> data/train_8000_capped/
uv run mlx_lm.lora --model mlx-community/Qwen3.5-2B-4bit --train --data data/train_8000_capped \
  --adapter-path adapters/2b-8k-capped --iters 2000 --batch-size 4 --learning-rate 1e-5 \
  --mask-prompt --max-seq-length 512 --grad-checkpoint --seed 0   # ~3 h on an M3 Pro

EVAL_SPLIT=val uv run python baseline.py mlx-community/Qwen3.5-2B-4bit adapters/2b-8k-capped   # choose
uv run python baseline.py mlx-community/Qwen3.5-2B-4bit adapters/2b-8k-capped                  # report
uv run python baseline.py always-exact
uv run python encoder.py 20000 capped
uv run python latency.py mlx-community/Qwen3.5-2B-4bit adapters/2b-8k-capped
uv run python probe.py mlx-community/Qwen3.5-2B-4bit adapters/2b-8k-capped   # is it still reading the input?
uv run python report.py                                  # results/RESULTS.md + macro_f1.png
uv run python errors.py results__llm_labels__sonnet adapters__2b-capped adapters__2b-8k-capped modernbert_20000_capped always-exact
```

## Repo map

| Path | What it is |
|---|---|
| `esci.py` | Load, split, prompt, parse, score, label mixes, bootstrap: the tested core |
| `prepare.py` · `baseline.py` · `encoder.py` · `latency.py` · `probe.py` | One script per step, each with a usage line at the top |
| `report.py` · `errors.py` | Turn `results/` into tables, the chart and the error analysis |
| `results/` | Every score as JSON, per-row answers in `preds/`, validation scores in `val/` |
| `docs/adr/` | Why each decision was made, in plain words |
| `docs/research/` | Background reading: where fine-tuned small models beat frontier ones |
| `GLOSSARY.md` | What Exact, Substitute, Complement and Irrelevant mean |

## License

Code: [Apache License 2.0](LICENSE).

Third-party: the ESCI dataset (Apache-2.0, Amazon), Qwen3.5 models (Apache-2.0, Alibaba Qwen) and ModernBERT (Apache-2.0, Answer.AI). The data and model weights are downloaded, not redistributed here.
