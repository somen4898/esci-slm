"""Score a model on the fixed eval sample. Set EVAL_SPLIT=val to score on validation (for choosing settings; test is for the final report only).
Usage: python baseline.py always-exact | <folder of id<TAB>label .tsv files> | <mlx model> [adapter dir]"""
import json
import os
import sys
import time
from pathlib import Path

import esci

name = sys.argv[1]
adapter = sys.argv[2] if len(sys.argv) > 2 else None
on_val = os.environ.get("EVAL_SPLIT") == "val"
rows = esci.sample(esci.split(esci.load())[1 if on_val else 2], n_rows=2000, seed=0)
start = time.perf_counter()
if name == "always-exact":
    pred = ["E"] * len(rows)
elif Path(name).is_dir():  # labels written outside this script, e.g. by Claude agents
    labels = dict(line.split("\t") for f in Path(name).glob("*.tsv") for line in f.read_text().splitlines())
    pred = [esci.parse_label(labels.get(str(i), "")) for i in rows.example_id]  # missing id = invalid
else:
    from mlx_lm import batch_generate, load
    model, tok = load(name, adapter_path=adapter)
    prompts = [tok.apply_chat_template([{"role": "system", "content": esci.SYSTEM},
                                        {"role": "user", "content": esci.to_prompt(r)}],
                                       add_generation_prompt=True, enable_thinking=False)
               for _, r in rows.iterrows()]
    texts = batch_generate(model, tok, prompts, max_tokens=4).texts
    pred = [esci.parse_label(t) for t in texts]
    print("sample answers:", texts[:8])
seconds = time.perf_counter() - start
result = {"model": name, "adapter": adapter, "rows": len(rows), "seconds": round(seconds, 1), **esci.score(rows.esci_label, pred)}
out = Path("results/val" if on_val else "results")
out.mkdir(parents=True, exist_ok=True)
stem = (adapter or name).replace('/', '__')
(out / f"{stem}.json").write_text(json.dumps(result, indent=2))
(out / "preds").mkdir(exist_ok=True)  # per-row answers, for error analysis
(out / "preds" / f"{stem}.tsv").write_text("".join(f"{i}\t{p or 'invalid'}\n" for i, p in zip(rows.example_id, pred)))
print(json.dumps(result, indent=2))
