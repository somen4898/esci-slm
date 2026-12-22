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

Background research: `docs/research/`.
