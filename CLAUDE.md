# esci-slm

Fine-tune a small open-weight model on Amazon ESCI query–product relevance (Exact / Substitute / Complement / Irrelevant), then compare its quality, cost and latency with frontier APIs and a cheap encoder baseline.

## The reader is learning

This is the owner's first fine-tuning project. Treat every step as a lesson:
- Explain each technical term in one plain sentence the first time it appears in a reply or doc.
- Record each real decision (model, data size, LoRA rank, metric, prompt format) as an ADR in `docs/adr/`. Open with an "In plain words" line, then the options considered and why we rejected them.

## How we build

- TDD with the `mattpocock-skills:tdd` skill: agree the seams with the owner, then go one red→green slice at a time.
- Tests prove the code around the model (data loading, prompt formatting, output parsing, metrics). Eval numbers prove the model: every eval run writes its numbers to `results/` before we move on.
- The test split stays held out: nothing from it reaches training, few-shot examples or prompt tuning.
- Code style: ponytail (smallest complete change, short and to the point).
- Before anything with per-use cost (frontier API calls, rented GPUs), state the estimated cost and a free alternative, and wait for a yes.

Background research: `docs/research/`.
