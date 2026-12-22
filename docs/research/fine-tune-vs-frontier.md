# When does a small fine-tuned model beat a frontier API?

Research date: 2026-12-22. Every number below is quoted from the linked source. "Secondary" means a blog or personal GitHub repo that I could not trace to a paper; treat it as a lead, not proof.

## Terms (plain language)

| Term | Meaning |
|---|---|
| Open-weight model | A model whose trained numbers (weights) you can download and run yourself (Qwen, Llama, Gemma). GPT/Claude/Gemini are only reachable through a paid API. |
| Frontier API | The biggest hosted models (GPT-4o/4.1/5, Claude, Gemini). You pay per token and cannot change them. |
| Parameters / "7B" | The count of learned numbers in a model. 7B = 7 billion. More parameters usually means more memory, slower, more capable at general tasks. |
| Prompting | Getting a model to do a task by writing instructions. No training happens. |
| Zero-shot / few-shot | Prompt with no worked examples / with a handful of examples. A frontier baseline that is only zero-shot is a weaker, easier-to-beat opponent. |
| Fine-tuning | Continuing a model's training on your own labelled examples so it specialises. |
| LoRA | Fine-tuning trick: freeze the model and train a small add-on (a few million numbers). Much cheaper in memory; this is what MLX-LM does by default. |
| QLoRA | LoRA on top of a 4-bit compressed model. Even less memory, small quality cost. |
| Full fine-tune | Update every weight. Higher ceiling, needs far more memory. Feasible on a laptop only for models around 1B or smaller. |
| Distillation | Using a big model's answers (or reasoning) as training data for a small model. |
| Quantization | Storing weights in fewer bits (4-bit instead of 16-bit) to shrink memory about 4x. |
| Token | A chunk of text (about 3/4 of a word). APIs bill per token; shorter prompts cost less. |
| Latency p50 / p95 | Time to respond: p50 = typical request; p95 = the slow 1-in-20. Report both; p95 is what users complain about. |
| vLLM | Open-source server that runs open models fast on a GPU (e.g. free Colab T4). |
| MLX / MLX-LM | Apple's array library for Apple Silicon / its LLM package for running and LoRA-training models on a Mac. |
| Accuracy | Share of predictions exactly right. Higher is better; 100% is perfect. Meaningful only if classes are roughly balanced. |
| Macro-F1 | Average of per-class F1 (balance of precision and recall), 0 to 1 (or 0-100). Punishes ignoring rare classes. Higher is better. |
| ROUGE | Word-overlap score between generated and reference text, 0 to 1. Weak proxy for quality; a fine-tune learns the reference style so it tends to look better than it is. |
| Schema validity | Share of outputs that parse as the required JSON/format. Hard pass/fail; target about 99%+. |
| pass@1 / pass^k (tau-bench) | Share of tasks solved on one attempt / solved in all k repeated attempts. pass^k is stricter and drops as k grows. |
| Train/test split | Test examples are never trained on. If the test set comes from the same distribution as training, a fine-tune has an easy win. |

## 1. Evidence: where small fine-tunes matched or beat frontier models

Win column: Y = beat, ~ = tie or within noise, N = lost. Read the Caveat column before believing it.

| # | Source | Task / dataset | Small model | Result vs frontier | Frontier baseline setup | Win | Caveat |
|---|---|---|---|---|---|---|---|
| 1 | [LoRA Land, Predibase, arXiv 2405.00732](https://arxiv.org/abs/2405.00732) | 31 tasks (GLUE, CoNLL++, DBPedia, legal, etc.) | 10 base models, mostly 7B; 4-bit LoRA | Abstract: "outperform base models by 34 points and GPT-4 by 10 points on average". Best model per task beat GPT-4 on 24/31, tied 1, lost 6 (Table 4, read via the [HTML](https://arxiv.org/html/2405.00732); my extraction tool paraphrased the table, so spot-check numbers) | gpt-4-0613, "simple zero or single-shot" prompts, same prompts for all models | Y | Outdated GPT-4; "best of 10 base models" per task is a picked winner; ROUGE on many tasks; eval capped at first 1,000 examples |
| 1a | same, Table 4 | Classification | best FT vs GPT-4 | covid accuracy 0.843 vs 0.309; jigsaw 0.867 vs 0.754; glue_mnli 0.899 vs 0.803; dbpedia 0.988 vs 0.965; glue_sst2 0.961 vs 0.942 | as above | Y | Biggest wins are odd-label tasks where zero-shot GPT-4 does not know the labelling convention; easy tasks (sst2, dbpedia) are near-ties |
| 1b | same | Extraction / NLG | conllpp (NER) ROUGE 0.989 vs 0.742; viggo 0.505 vs 0.374 | as above | as above | Y | GPT-4 was not shown the exact output format; learning the format is most of the gap |
| 1c | same | Where small LOST | magicoder (code) HumanEval 0.433 vs 0.829; mmlu 0.589 vs 0.774; arc_combined 0.915 vs 0.947; glue_wnli 0.873 vs 0.930 | as above | as above | N | Matches the "knowledge / reasoning loses" prior |
| 1d | same | customer_support task | accuracy 1.000 vs 1.000 | tie | as above | ~ | Perfect score for both: task is trivially easy, tells you nothing |
| 2 | [APIGen / xLAM, Salesforce, arXiv 2406.18518](https://arxiv.org/html/2406.18518) | Function calling, Berkeley Function-Calling Leaderboard (BFCL) | xLAM-7B (FC), xLAM-1B | BFCL overall at 06/15/2024: xLAM-7B 85.65 (rank 6), xLAM-1B 74.41 (rank 24) vs GPT-4o-2024-05-13 FC 82.94, GPT-4-1106 FC 85.88, GPT-4-0125 FC 84.65, Claude-3-Opus Prompt 87.65 | Leaderboard entries in FC and Prompt modes | ~ | Mixed: 7B beat GPT-4o and some GPT-4 variants, lost to others. Snapshot is old. Abstract says "1st position" (a different snapshot) while the table says rank 6 |
| 3 | [APIGen-MT / xLAM-2, arXiv 2504.03601](https://arxiv.org/html/2504.03601) | Multi-turn tool use: tau-bench (retail + airline), BFCL v3 | xLAM-2-8b-fc-r, 70b | tau-bench pass@1 (Retail / Airline / Overall): 8B 58.2 / 35.2 / 46.7 vs GPT-4o-2024-11-20 62.8 / 43.0 / 52.9 and Claude 3.5 Sonnet 62.6 / 36.0 / 49.3. 70B: 67.1 / 45.2 / 56.2. BFCL v3 (04/03/2025): 8B 72.83 (rank 4) vs GPT-4o 72.08 Prompt | Default naive user simulator, 5+ trials averaged, no prompt tuning | 8B: N on tau-bench; Y on BFCL | At 8B it does NOT beat GPT-4o on tau-bench; only the 70B does. Model card is [cc-by-nc-4.0, research only](https://huggingface.co/Salesforce/Llama-xLAM-2-8b-fc-r). Needs a synthetic multi-turn data pipeline; not a short project |
| 4 | [Distilling step-by-step, Google, arXiv 2305.02301](https://arxiv.org/abs/2305.02301) | 4 NLP benchmarks | T5 770M | Beats few-shot PaLM 540B on one benchmark using 80% of the training data | few-shot PaLM 540B (2023) | Y | Not a current frontier API, not LoRA. Cite the idea (train on LLM rationales), not the numbers |
| 5 | [Oumi blog, vendor, 2026](https://oumi.ai/blog/building-customer-support-with-a) | Banking77 intent, 77 classes | Qwen3.5-0.8B, full fine-tune, 1h08m | 88.8% vs GPT-5.4 82.5%, Opus-4.6 81.3%, GPT-5.4-mini 78.0%. About $0.01 vs $1.08-$2.13 per 1k queries; 80 ms median | Zero-shot; more in-context examples add about 1 pt | Y | Vendor marketing; single run, no confidence interval; blog is unclear whether test data leaked into training; latency given only for the fine-tune |
| 6 | [tinytriage repo, secondary, personal](https://github.com/Johnson-f/tinytriage) | Banking77 (3,076 test) and CFPB complaints (1,000 test) | Qwen2.5-1.5B + LoRA | Banking77: 93.4% vs Claude Sonnet 5.5 83.4%, Haiku 5.5 76.1%, untuned Qwen 44.6%. p50/p95 0.51s/0.59s vs 1.48s/2.17s. $0.0036 vs $2.15 per 1k. CFPB: 77.5% vs 75.6% (author: within noise) | Full 77-label list in prompt, reasoning off | Y (Banking77), ~ (CFPB) | Unreviewed personal repo. Self-hosted cost excludes idle and a 1-4 min cold start. Good template for a clean report |
| 7 | [southworks repo, secondary](https://github.com/southworks/llm-finetuning-pocs) | Banking77 (3,080 test) | Qwen3.5-0.8B LoRA, Qwen3-0.6B LoRA | 86.88% and 85.06% vs GPT-4o agent 78.15%, GPT-5.6 Luna direct 85.19% | Agent wrapper; prompts not described | Y vs GPT-4o; ~ vs newest | Win over the newest model is only about 1.7 pts |
| 8 | [Cost-Aware Abstention, arXiv 2610.31657](https://arxiv.org/abs/2610.31657) | IT ticket routing, 47,837 tickets, 8 classes | DistilBERT (not an LLM); TF-IDF + logistic regression | DistilBERT 0.879 vs best prompted LLM 0.477 accuracy | Zero/few-shot, 1,000-ticket subset | Y | Label scheme is dataset-specific so prompted LLMs cannot guess it. Lesson: include a TF-IDF baseline, it was the best cost-aware policy |
| 9 | [Fine-tuning strategy for support LLMs, arXiv 2609.27262](https://arxiv.org/abs/2609.27262) | 8 support datasets (4 public, 4 private) | 13 open models, 0.6B-32B | Multi-task full fine-tuning is the best default "at every model size we test" | No GPT/Claude comparison in the paper | n/a | Useful for method, not for beating frontier |
| 10 | [Ertas blog, unverified secondary](https://www.ertas.ai/blog/fine-tuning-small-models-vs-gpt4) | Ecommerce ticket classification (15 categories); extraction | Llama 3.1 8B | 94.1% vs GPT-4o 5-shot 89.2%, zero-shot 82.4%; extraction F1 95.7 vs 91.3; p50 160 ms vs 1,200 ms | not verified | Y? | Vendor blog, data source unclear, lists self-host cost as $0.00. Do not cite as evidence |
| 11 | [HN thread quoting OpenPipe founder, unverified secondary](https://news.ycombinator.com/item?id=40843848) | Summarisation, QA, extraction, classification | Llama 3 8B | Claimed to beat GPT-4 on 3 of 4 tasks | LLM-as-judge | ? | I could not retrieve the original OpenPipe post; unverified |

### Search gaps
- No peer-reviewed 2025-26 paper found comparing a LoRA 8B-or-smaller model with a current frontier model on a support task with strong prompting. The cleanest support-task evidence is vendor blogs and personal repos (rows 5-7).
- Hammer, NexusRaven, Anyscale, Databricks and Hugging Face case studies: not verified in this session (primary pages not reached).
- Frontier baselines in 2024 papers (GPT-4-0613, GPT-4o-05-13) are stale. Re-run against a current model.

## 2. Task types: where fine-tunes win vs lose

| Task type | Verdict | Evidence |
|---|---|---|
| Classification with a custom label set (intent, ticket category, routing) | Reliable win | Label scheme is learned from data; a prompted model has to guess it. Rows 1a, 5, 6, 8. Gap shrinks with few-shot examples (row 10: GPT-4o 82.4 zero-shot to 89.2 five-shot) |
| Structured JSON extraction to a fixed schema | Usually wins | Small model learns exact format; validity approaches 100%. Rows 1b, 10. Frontier closes the gap with JSON mode plus examples |
| Single-turn function / tool calling | Wins on narrow benchmarks | xLAM-7B at or above GPT-4o on BFCL 2024 (row 2) |
| Multi-turn agentic tool use | Not at 8B | xLAM-2-8b 46.7 vs GPT-4o 52.9 on tau-bench (row 3); only the 70B won |
| Short rewriting / headlines | Wins on ROUGE, quality uncertain | tldr_headline_gen ROUGE 0.441 vs 0.175 (row 1). Needs human or judge check |
| Math / code / open-ended reasoning | Mostly loses | magicoder 0.433 vs 0.829. gsm8k was an FT win (0.569 vs 0.373) but against a stale GPT-4 and a low absolute score |
| Broad knowledge QA | Loses | mmlu 0.589 vs 0.774 (row 1c) |
| Long context | No evidence in sources above | Small models have shorter usable context and MLX training memory grows with sequence length. Assume it loses |

Rule of thumb from the data: win when (a) the output space is narrow, (b) labels are specific to your company, (c) you have thousands of labelled examples. Lose when the task needs world knowledge or multi-step reasoning.

## 3. Public customer-support / ecommerce datasets

| Dataset | Size | Labels | Licence | Synthetic? | Fit for a hard-metric project |
|---|---|---|---|---|---|
| [Bitext customer-support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | 26,872 Q/A pairs (about 1,000 per intent) | 27 intents, 10 categories (ORDER, REFUND, SHIPPING_ADDRESS, ...) | cdla-sharing-1.0 | YES, "hybrid synthetic", generated with NLG tooling | Ecommerce-flavoured but likely very easy (my expectation, not measured here; the card gives no baseline). LoRA Land's own "customer_support" task scored 1.000 for both. A win here means nothing; use as extra training data only |
| [Banking77](https://huggingface.co/datasets/PolyAI/banking77) | 13,083 (10,003 train / 3,080 test) | 77 intents | CC BY-4.0 | Not stated on the HF card (it says "[More Information Needed]"); check the original paper before claiming human-written | Best hard-metric intent task. Confusable fine-grained classes. Prompted frontier sits about 76-83%; fine-tunes 87-94% (rows 5-7). Banking, not retail, but transfers |
| [CLINC150 (clinc_oos)](https://huggingface.co/datasets/clinc/clinc_oos) | 59,275 rows; "plus": 15,250 train / 3,100 val / 5,500 test | 150 intents across 10 domains + out-of-scope | cc-by-3.0 | Crowd-written from scenarios, not real logs | Adds out-of-scope detection (metric: OOS recall). Some domains are commerce-like |
| [ABCD (ASAPP)](https://github.com/asappresearch/abcd) | 10K+ human-to-human dialogues | 55 intents; tasks: action state tracking, cascading dialogue success | MIT | Human role-play, not synthetic | Closest to real support workflows (policy-following). Harder, more setup. The HF mirror returned 401 when I tried, use GitHub |
| [tau-bench](https://github.com/sierra-research/tau-bench) | retail + airline domains; task counts not on README | pass^k with simulated user and tool environment | MIT | LLM-simulated users | A benchmark, not a training set; needs a user-simulator LLM (API cost). 8B loses to GPT-4o (row 3). Not suitable as the main project |
| [MultiWOZ 2.2](https://huggingface.co/datasets/pfb30/multi_woz_v22) | 8,438 train / 1,000 val / 1,000 test dialogues | dialogue acts, active_intent, slot values | Apache-2.0 | Human-human Wizard-of-Oz | Hotels/trains, not commerce. Metric: joint goal accuracy |
| [Schema-Guided Dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) | 20,000+ dialogues, 20 domains | intents, slots, dialogue state, service calls | CC BY-SA 4.0 | Partly: simulator + crowd paraphrase | Closest to function-calling-shaped labels. Not support-specific |
| CFPB consumer complaints (used by [tinytriage](https://github.com/Johnson-f/tinytriage)) | tens of thousands | product, issue | US government data; verify before use (I did not check a dataset card) | Real | Real messy text; labels are chosen by filers. Finance, not retail |

Warning on easy data: if a prompted model with the label list already scores above 95%, a fine-tune "win" is a rounding error. Banking77 leaves 15+ points of headroom, which is why it appears in every row above.

## 4. Feasibility on Apple M3 Pro, 18 GB (MLX-LM LoRA)

Sources: [mlx-lm README](https://github.com/ml-explore/mlx-lm) and [LORA.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md). The README says it supports "low-rank (LoRA) and full-model fine-tuning, including quantized models". Passing a quantized model to `--model` makes the run QLoRA. LORA.md memory flags: `--batch-size` (default 4; try 2 or 1), `--num-layers` (default 16; try 8 or 4), `--grad-checkpoint`, shorter sequences, `--grad-accumulation-steps`. Note: the LORA.md text I fetched lists older families (Mistral, Llama, Phi2, Qwen2, Gemma, ...); the current code is newer.

Architecture folders in [mlx_lm/models](https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models) (GitHub API listing, 2026-12-22): `qwen2`, `qwen3`, `qwen3_5`, `llama`, `gemma3`, `phi3`, `smollm3`, `olmo2`, `granite`, `lfm2`. Llama 3.2 and SmolLM2 should load through `llama` (my inference; confirm with a 20-step trial run).

Memory estimates are MY arithmetic: weights only, about 2 bytes/param in 16-bit and 0.5 in 4-bit, then roughly 1.3-2x for LoRA optimizer state and activations. The README publishes no per-model numbers. macOS gives the GPU about two thirds to three quarters of RAM by default (my knowledge; the README documents `sudo sysctl iogpu.wired_limit_mb=N` to raise it). Assume 12-13 GB usable.

| Base model | Weights 16-bit / 4-bit | LoRA fit at 18 GB | Notes |
|---|---|---|---|
| Qwen3-0.6B / Qwen3.5-0.8B | 1.2-1.6 GB / 0.4 GB | Easy, even full fine-tune | Used in rows 5 and 7. Minutes per run |
| Llama 3.2 1B | 2.5 GB / 0.7 GB | Easy | Llama licence applies |
| Qwen2.5-1.5B | 3 GB / 1 GB | Easy | Row 6 model |
| SmolLM3-3B, Llama 3.2 3B, Qwen2.5-3B | 6 GB / 1.7 GB | OK at batch 1-2, sequence 512 or less | Comfortable |
| Qwen3-4B, Gemma 3 4B | 8 GB / 2.3 GB | QLoRA comfortable; 16-bit LoRA tight, use `--grad-checkpoint` | Best quality ceiling that is realistic locally |
| 7-8B (Llama 3.1 8B, Qwen3-8B) | 16 GB / 4.5 GB | QLoRA only, small batch, short sequences; fails if other apps are open | Not recommended for a first project |

Serving for the cost/latency comparison: MLX-LM can serve locally; vLLM on a free Colab T4 (16 GB) can serve a 1-4B model in 16-bit. Free Colab sessions are interruptible; record the exact GPU and settings.

## 5. Shortlist (ranked)

| Rank | Task | Dataset | Metric | Base model | Frontier baseline | Why a fine-tune plausibly wins | Main risk |
|---|---|---|---|---|---|---|---|
| 1 | 77-way support intent classification | Banking77 (CC BY-4.0), official 3,080 test set | Accuracy + macro-F1; invalid-output rate; p50/p95 latency; $ per 1k requests | Qwen3-0.6B or Qwen2.5-1.5B LoRA; optionally Qwen3-4B QLoRA | Current GPT mini-tier and Claude Haiku/Sonnet with full label list, zero-shot and 5-shot; plus TF-IDF+LR and DistilBERT baselines | Dataset-specific labels; three independent sources show +5-10 pts over prompted frontier (rows 5-7) at 1/100-1/1000 the cost | Crowded topic, so it will not stand out; banking not ecommerce; keep test strictly held out |
| 2 | Intent + out-of-scope detection, then route | CLINC150 "plus" (cc-by-3.0); optional Bitext as train-only extra | Accuracy on 150 in-scope; OOS recall and precision; macro-F1 | Qwen3-1.7B / Qwen3-4B QLoRA | Same frontier set, prompted with intent list plus "out_of_scope" | Prompted models over-answer out-of-scope queries; a fine-tune learns the boundary. Differentiates from plain Banking77 | Not ecommerce-specific; confusable-intent gap vs frontier may be smaller |
| 3 | Ticket to structured JSON action (intent + slots) | Bitext (train-only, synthetic) + ABCD (human-human) for test and action labels; derive a JSON schema | Schema validity %, exact match on all fields, per-field F1 | Qwen3-4B QLoRA | GPT mini-tier and Claude Haiku with JSON mode and schema in the prompt | Closest to a real support pipeline; fixed schema gives about 100% validity and a short prompt (cost/latency win) | Highest effort; needs a label-conversion script; Bitext-to-ABCD distribution shift; frontier with structured output may tie on accuracy |

What a credible write-up needs: name and date of every frontier model; zero-shot and few-shot results; a no-LLM baseline; a test set that never touched training; p50 and p95 latency and $ per 1k requests with assumptions stated; multiple seeds or confidence intervals (row 6's author concedes a 1.9-pt lead on 1,000 examples is within noise).
