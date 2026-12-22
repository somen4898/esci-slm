# Base model research for the ESCI LoRA fine-tune (as of 2026-12-22)

Task: query + product title -> one of Exact / Substitute / Complement / Irrelevant. Train with LoRA on an M3 Pro 18 GB via MLX-LM, serve on a free Colab T4 (16 GB) via vLLM.

New terms, one line each:
- **LoRA**: train a small add-on set of weights instead of the whole model, so it fits in laptop memory.
- **QLoRA**: LoRA on top of a 4-bit compressed model; uses much less memory ([mlx-lm LORA.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md): a quantized `--model` triggers QLoRA).
- **MoE (mixture of experts)**: a big model where only a few "experts" run per token (35B-A3B = 35B total, 3B active). Still needs memory for all 35B, so too big for us.
- **Thinking model**: writes hidden step-by-step reasoning before the answer. Slow and wasteful for a 4-label classifier.
- **Release dates** below are the first-upload date on the Hugging Face (HF) API, not necessarily the announcement date.

Method: HF model cards and `huggingface.co/api/models` metadata, the [mlx-lm models folder](https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models) (latest release [v0.32.2](https://github.com/ml-explore/mlx-lm/releases), 2026-10-16), the [vLLM models folder](https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/models) (latest [v0.35.0](https://github.com/vllm-project/vllm/releases), 2026-12-08), and the [mlx-community](https://huggingface.co/mlx-community) org.

## 1. Landscape (big models, context only, none fit our hardware)

| Family | Latest version seen | Sizes | Released | Licence | Strong at |
|---|---|---|---|---|---|
| Qwen | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 35B MoE (3B active) | 2026-12-03 | Apache-2.0 | General, multimodal. Only Qwen4 model so far; no small Qwen4 found |
| Qwen | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), [2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B), [Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | 27B dense, 180B, 2.4T MoE | 2026-08 | 27B Apache-2.0; 2.4T is custom "qwen3.8-max"; Flash-Next is "qwen-community-1.0" (**read before commercial use**) | Frontier general use |
| Qwen | [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-4B) | 0.8B, 2B, 4B, 9B, 27B, 35B-A3B, 122B-A10B, 397B-A17B | 2026-02 | Apache-2.0 | Only current Qwen family with small sizes |
| Gemma 4 | [gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it), [31B](https://huggingface.co/google/gemma-4-31B-it) | E2B, E4B, 12B, 26B-A4B, 31B | 2026-03 to 05 | Apache-2.0 (per card) | Reasoning, 140+ languages in pretraining |
| DeepSeek | [V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [V4-Pro-0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813) | ~763B, ~1.65T MoE | 2026-12-12, 2026-08-13 | MIT | Frontier open weights |
| Mistral | [Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B), [Small 4](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603), [NemoChonk preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) | 1T-A52B, 119B, 422B-A24B | 2026-09-30, 2026-01-23, 2026-12-16 | Large 4 "other" (unread); Small 4 Apache-2.0; NemoChonk custom **ecosystem licence** | Multilingual, general |
| Kimi / GLM / MiniMax | [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro), [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3), [MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) | 2.78T, 753B, 220B | 2026-11-02, 2026-08-25, 2026-10-17 | Each custom "other" licence (**not read; treat as restrictive**) | Agents, coding |
| Llama | [Llama-4](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct) | Scout, Maverick (MoE) | 2025-04 | Llama 4 community licence, gated | No newer Llama on the [org page](https://huggingface.co/meta-llama) |
| IBM Granite | [granite-4.2](https://huggingface.co/ibm-granite/granite-4.2-30b) | 3B, 8B, 30B | 2026-08-07 | Apache-2.0 | Enterprise, tool use |
| OLMo / Ai2 | [Olmo-Hybrid-7B](https://huggingface.co/allenai/Olmo-Hybrid-Instruct-DPO-7B), [Research-Preview-72B-A4B](https://huggingface.co/allenai/Olmo-Research-Preview-72B-A4B-Base) | 7B, 72B-A4B | 2026-02, 2026-12-15 | 7B Apache-2.0; 72B "olmo-research-preview", gated | Fully open data and code |
| OpenAI gpt-oss | [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b) | 20B, 120B | 2025-08-04 | Apache-2.0 | Reasoning |
| NVIDIA | [Nemotron-Labs-Cascade-3](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) | 30B-A3B | 2026-12-18 | OpenMDW 1.1 | Newest in this list |

Takeaway: the small-model (under 5B) field is thinner than the big-model field. The best-supported small families are Qwen3.5, Gemma 4 E2B/E4B, Granite 4.2, Ministral 3, LFM3.

## 2. Candidates, 0.5B to 4B (plus a few up to 9B)

How to read: "MLX arch" = file exists in [mlx_lm/models](https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models). "mlx-community" = converted weights exist (searched via HF API). "vLLM" = file exists in [vllm models folder](https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/models). Benchmarks are the vendors' own numbers, so treat as rough.

| Model | Params | Licence | Released | MLX arch | mlx-community | vLLM | Multilingual | Relevant benchmark (vendor-reported) | Notes |
|---|---|---|---|---|---|---|---|---|---|
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 0.87B | Apache-2.0 | 2026-02-28 | Yes: [qwen3_5](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3_5.py) | [Yes](https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit) | Yes: [qwen3_5.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5.py) | 201 languages | IFEval 52.1 non-thinking, 44.0 thinking (card) | Non-thinking by default. Card warns it loops in thinking mode. Best for a first pipeline smoke test |
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | 2.27B | Apache-2.0 | 2026-02-28 | Yes (qwen3_5) | [Yes](https://huggingface.co/mlx-community/Qwen3.5-2B-4bit) | Yes | 201 languages | IFEval 61.2 non-thinking, 78.6 thinking (card) | Non-thinking by default. Card: meant for "task-specific fine-tuning" |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 4.66B (incl. vision) | Apache-2.0 | 2026-02-27 | Yes (qwen3_5) | [Yes](https://huggingface.co/mlx-community/Qwen3.5-4B-4bit) | Yes | 201 languages | IFEval 89.8 (card table, mode not labelled in my extraction) | **Thinking by default**; turn off (see below) |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | 9.65B | Apache-2.0 | 2026-02-27 | Yes (qwen3_5) | [Yes](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit) | Yes | 201 languages | IFEval 91.5 (card table) | Thinking by default. Needs 4-bit on both Mac and T4; tight |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | 4.02B | Apache-2.0 | 2025-08-05 | Yes: [qwen3](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3.py) | [Yes](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) | Yes (older, mature arch) | Yes (not re-checked) | IFEval 83.4 (in the [Qwen3.5-2B card](https://huggingface.co/Qwen/Qwen3.5-2B) comparison table) | Non-thinking-only "Instruct" variant, plain transformer. Safe fallback |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | 2.03B | Apache-2.0 | 2025-04-27 | Yes (qwen3) | Yes (not re-searched) | Yes | Yes (not re-checked) | IFEval 68.2 (same table, non-thinking) | Hybrid thinking model; switch is `enable_thinking=False` (from Qwen3 docs, not re-fetched) |
| [Gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) | 2.3B effective, 5.1B with embeddings | Apache-2.0 | 2026-03-02 | Yes: [gemma4](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/gemma4.py), [gemma4_text](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/gemma4_text.py) | [Yes](https://huggingface.co/mlx-community/gemma-4-e2b-it-4bit) | Yes: [gemma4.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/gemma4.py) | 35+ supported, 140+ in pretraining | MMLU-Pro 60.0, MMMLU 67.4 (card; no IFEval given) | Thinking is opt-in. Raw weight size is closer to 5B |
| [Gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | 4.5B effective, 8.0B with embeddings | Apache-2.0 | 2026-03-02 | Yes (gemma4) | [Yes](https://huggingface.co/mlx-community/gemma-4-e4b-it-4bit) | Yes | Same | MMLU-Pro 69.4, MMMLU 76.6 (card) | Roughly 8B of weights: 4-bit on Mac; fp16 (~16 GB) will **not** fit a T4 |
| [Granite-4.2-3B](https://huggingface.co/ibm-granite/granite-4.2-3b) | 3.66B | Apache-2.0 | 2026-08-07 | Yes: [granite](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/granite.py) | Not under mlx-community by search; IBM publishes [official MLX](https://huggingface.co/ibm-granite/granite-4.2-3b-q8-mlx) | Yes: [granite.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/granite.py) | 12 tested languages | IFBench 74.33 (card, thinking presumed) | **Thinking by default**; `enable_thinking=False` in chat template |
| [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) | 1.73B | **LFM Open License v1.0 (custom; terms not read)** | 2026-10-23 | Yes: [lfm3](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/lfm3.py) | Only [OptiQ-4bit](https://huggingface.co/mlx-community/LFM3-1.7B-OptiQ-4bit); LiquidAI has [official MLX](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | Yes: [lfm3.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/lfm3.py) | 16 languages listed | None found on card | New hybrid (non-transformer) design; card says "made to be specialized" by fine-tuning. Less battle-tested |
| [Ministral-3-3B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) | 3.85B (incl. vision) | Apache-2.0 | 2025-10-31 | Yes: [ministral3](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/ministral3.py), [mistral3](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/mistral3.py) | [Yes](https://huggingface.co/mlx-community/Ministral-3-3B-Instruct-2512-4bit) | Yes: [mistral3.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/mistral3.py) | 11+ languages | Arena Hard etc. on [card](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) (not classification) | No thinking in the Instruct variant (separate [Reasoning variant](https://huggingface.co/mistralai/Ministral-3-3B-Reasoning-2512)) |
| [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) | 3.84B | MIT | 2025-02-19 | Yes: [phi3](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/phi3.py) | [Yes](https://huggingface.co/mlx-community/Phi-4-mini-instruct-4bit) | Likely (Phi3 maps to the llama code); not verified | Yes (card) | See [card](https://huggingface.co/microsoft/Phi-4-mini-instruct) | Older. Non-thinking |
| [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | 3.08B | Apache-2.0 | 2025-07-08 | Yes: [smollm3](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/smollm3.py) | [Yes](https://huggingface.co/mlx-community/SmolLM3-3B-4bit) | Not verified | 6 languages | IFEval 76.7 (card, likely no-think table) | Thinking by default; `/no_think` in system prompt or `enable_thinking=False` |
| [Aion-1.0-Instruct-2.3B](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B) | 2.29B | MIT | 2026-11-18 | **No** (no `aion` file) | No | Not verified | 8 languages | IFEval 83.90, IFBench 32.0 (card) | Newest small model I found, but cannot train it in MLX-LM today |
| [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | 3.21B | **Llama 3.2 community licence, gated** | 2024-09-18 | Yes: [llama](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/llama.py) | Yes (not re-searched) | Yes | 8 languages (from memory) | None checked | Old, restrictive licence, no newer small Llama. Skip |

### Switching thinking off (important for a 4-label classifier)

| Model | How |
|---|---|
| Qwen3.5-0.8B / 2B | Already off by default ([card](https://huggingface.co/Qwen/Qwen3.5-2B)). To force: `chat_template_kwargs: {"enable_thinking": false}` |
| Qwen3.5-4B / 9B | On by default; pass `"chat_template_kwargs": {"enable_thinking": false}` ([card](https://huggingface.co/Qwen/Qwen3.5-4B)). Card says the old `/think` and `/nothink` switches are **not** supported |
| Gemma 4 | Off unless the system prompt starts with `<|think|>`; or `enable_thinking=False` ([card](https://huggingface.co/google/gemma-4-E2B-it)) |
| Granite 4.2 | `enable_thinking=False` makes the prompt end with an empty `<think></think>` ([card](https://huggingface.co/ibm-granite/granite-4.2-3b)) |
| SmolLM3 | `/no_think` in system prompt, or `enable_thinking=False` ([card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B)) |

Key point: when we fine-tune, we write the training text ourselves, so we put only the label as the answer and use the same no-thinking chat template at training and serving time. The model then learns to output the label directly, whatever its default mode was.

## 3. Encoder baseline

An encoder reads the whole input and outputs a label from a small classification layer; it cannot write text. ESCI is a pure "pick 1 of 4" task, so an encoder is a fair, cheap yardstick: if a 150M encoder matches a 2B LLM, the LLM is not earning its cost.

| Model | Params | Licence | Why | Link |
|---|---|---|---|---|
| ModernBERT-base (and -large 396M) | 150M | Apache-2.0 | Modern English encoder, 2024-12 | [HF](https://huggingface.co/answerdotai/ModernBERT-base) |
| DeBERTa-v3-base (and -large) | ~184M (not in API; from memory) | MIT | Long-standing strong classification baseline, 2022 | [HF](https://huggingface.co/microsoft/deberta-v3-base) |
| mmBERT-base (optional) | not verified | MIT | Multilingual encoder, 2025-07; only if we use non-English ESCI rows | [HF](https://huggingface.co/jhu-clsp/mmBERT-base) |

I found no newer encoder family than these from the big labs (search for ModernBERT returned only fine-tunes). Not verified: whether a 2026 encoder exists elsewhere.

## 4. Recommendation

| Slot | Model | Why |
|---|---|---|
| Start with | **Qwen3.5-2B** (4-bit for QLoRA on Mac). Optional 5-minute pipeline test on Qwen3.5-0.8B first | Apache-2.0; `qwen3_5` supported in both MLX-LM and vLLM; mlx-community weights exist; non-thinking by default; 201 languages; card says it targets task-specific fine-tuning; small enough for minute-scale runs |
| Try second | **Qwen3.5-4B** with thinking disabled | Same code path and chat template as the first, so only the model name changes. ~9 GB in fp16 fits a T4 and 4-bit fits the Mac comfortably |
| Fallback if Qwen3.5 misbehaves on T4 or in LoRA | **Qwen3-4B-Instruct-2507** | Plain transformer, non-thinking only, mature support everywhere |
| Cross-family check (optional) | Gemma-4-E2B-it or Granite-4.2-3B | Different pretraining; guards against a Qwen-specific result |
| Baseline | ModernBERT-base, then DeBERTa-v3-base | Cheap yardstick |

Context: [eCeLLM (arXiv 2402.08831)](https://arxiv.org/abs/2402.08831) instruction-tuned general LLMs on e-commerce tasks, including Phi-2 (2.7B) and Llama-2 13B-chat as base models, and beat GPT-4 in-domain. Those bases are two generations behind today's 2B to 4B models, so a Qwen3.5-2B or 4B should be a reasonable start; their result suggests fine-tuning small models is worthwhile, not that our numbers will match.

Why not bigger first: Qwen3.5-9B and Gemma-4-E4B need 4-bit even on the T4, and each run is several times slower on the Mac.

## 5. Unverified, and risks to test early

- **T4 serving**: T4 has no native bf16 and an older GPU generation. I did not confirm that vLLM v0.35 runs Qwen3.5 (hybrid Gated-DeltaNet layers per its card) or Gemma 4 well on a T4, or that fp16 is numerically safe for them. Test this before training long.
- Card says Qwen3.5 needs a recent vLLM ("main branch" at time of writing); version needed on Colab not checked.
- mlx-lm training for `qwen3_5` / `gemma4` LoRA: model files exist, but [LORA.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md) lists only older families (Qwen2, Gemma, etc.). Not run by me.
- Memory on 18 GB for each model was not measured; sizes are from HF parameter counts.
- Qwen3.5-4B IFEval (89.8) mode not confirmed; Qwen3.5 small IFEval numbers are from the card tables with columns read by me.
- Licences for Large 4, Kimi, GLM, MiniMax, LFM Open License v1.0, Llama 3.2 terms not read in full.
- vLLM support for Phi-4-mini, SmolLM3, Aion, Llama-3.2 inferred, not checked file-by-file; Qwen3-1.7B, Llama-3.2 mlx-community weights not re-searched.
- DeBERTa-v3 parameter counts and mmBERT size not verified. No Gemma 4 / Qwen3.5 reports on product-relevance classification found.
