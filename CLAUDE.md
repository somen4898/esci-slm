# esci-slm

Fine-tune a small open-weight model on Amazon ESCI query–product relevance (Exact / Substitute / Complement / Irrelevant), then compare its quality, cost and latency with frontier APIs and a cheap encoder baseline.

## The reader is learning

This is the owner's first fine-tuning project. Treat every step as a lesson:
- Explain each technical term in one plain sentence the first time it appears in a reply or doc.
- Record each real decision (model, data size, LoRA rank, metric, prompt format) as an ADR in `docs/adr/`. Open with an "In plain words" line, then the options considered and why we rejected them.

## How we build

- Claude drives the coding; the owner learns by following along. Before running anything (a training run, an eval, a data step), explain first: what we're doing, why (the question it answers), the settings that matter in plain words, and what result we expect. Then run it, then compare the result with the expectation. Explaining after the fact doesn't count.
- Choose seams, slices and routine technical decisions yourself. Ask the owner only about cost, scope changes, or anything hard to reverse.
- TDD with the `mattpocock-skills:tdd` skill: one red→green slice at a time.
- Tests prove the code around the model (data loading, prompt formatting, output parsing, metrics). Eval numbers prove the model: every eval run writes its numbers to `results/` before we move on.
- The test split stays held out: nothing from it reaches training, few-shot examples or prompt tuning.
- Code style: ponytail (smallest complete change, short and to the point).
- Before anything with per-use cost (frontier API calls, rented GPUs), state the estimated cost and a free alternative, and wait for a yes.

## Before any training or eval run

Read `docs/adr/`. The lessons we paid for:
- LR 1e-5 with mlx-lm: its LoRA scale is 20, so 1e-4 collapses the model to one constant answer (ADR-0003).
- Always pass `--grad-checkpoint`: Qwen3.5 runs out of GPU memory without it (ADR-0003).
- Judge runs by exam scores and `probe.py` (is the model still reading the input?), never by training loss.
- Choose settings on validation (`EVAL_SPLIT=val`). The test score is recorded, never used to choose (ADR-0004).
- One heavy job at a time, including CPU scripts that call `esci.load()` (`errors.py`, `prepare.py`): the Mac's CPU and GPU share memory, and a parallel data load ran a ModernBERT training out of GPU memory. Parallel jobs also skew timings.

Commands: `uv run pytest`, `python prepare.py <n> [natural|balanced|capped]`, `python baseline.py <model> [adapter]`, `python report.py`.

Background research: `docs/research/`.
