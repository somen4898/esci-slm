# Base model: Qwen3.5-2B, with a smoke test on Qwen3.5-0.8B first

**In plain words:** we fine-tune a 2-billion-parameter Qwen model because it's the smallest recent model that can plausibly learn the task, and small means each training run on the Mac takes minutes, so we can try many things.

We LoRA-tune [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) (Apache-2.0, 2.27B params, Feb 2026) in 4-bit (QLoRA) on an M3 Pro with 18 GB. The `qwen3_5` architecture is in both mlx-lm and vLLM, mlx-community publishes converted weights, and thinking mode is off by default, so the model can answer with a bare label. Before any real run, a few-minute run on Qwen3.5-0.8B proves the pipeline end to end. Qwen3.5-4B is the planned second model: it needs only a name change, but thinking must be switched off (`enable_thinking=false`).

## Considered options

- **Qwen3-4B-Instruct-2507:** older, plain architecture, supported everywhere. Kept as the fallback if Qwen3.5's hybrid layers fail in mlx-lm LoRA or in vLLM on a T4.
- **Gemma-4-E2B, Granite-4.2-3B:** reserved as a cross-family check, so a good result isn't just a Qwen quirk.
- **7–9B models:** they need 4-bit even to serve on a T4, and each run would be several times slower. That's too slow for learning by iteration.
- **Microsoft Aion-1.0-2.3B:** newest small model found, but mlx-lm has no architecture for it, so we can't train it here.
- **Llama-3.2-3B:** older, with a gated and restrictive licence.

## Consequences

Two things are unproven and get tested before any long run: mlx-lm LoRA on `qwen3_5` (the 0.8B smoke test), and vLLM serving Qwen3.5 on a free Colab T4, which has no bf16. Full evidence: [docs/research/base-models.md](../research/base-models.md).

## Status (end of project)

The 0.8B smoke test and all 2B runs were done on the Mac with mlx-lm. Not done: vLLM serving on a Colab T4, the Qwen3.5-4B second model, and the Gemma/Granite cross-family check. The project ended at the 2B model, so the result may be a Qwen quirk.
