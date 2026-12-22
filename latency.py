"""Single-request latency on this Mac (batch size 1, like a live request). Usage: python latency.py <mlx model> [adapter dir]"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from mlx_lm import generate, load

import esci

name, adapter = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
rows = esci.sample(esci.split(esci.load())[2], n_rows=2000, seed=0).sample(105, random_state=1)
model, tok = load(name, adapter_path=adapter)
prompts = [tok.apply_chat_template([{"role": "system", "content": esci.SYSTEM}, {"role": "user", "content": esci.to_prompt(r)}],
                                   add_generation_prompt=True, enable_thinking=False) for _, r in rows.iterrows()]
times = []
for i, p in enumerate(prompts):
    start = time.perf_counter()
    generate(model, tok, p, max_tokens=4)
    if i >= 5:  # first 5 are warm-up (loading kernels, caches)
        times.append((time.perf_counter() - start) * 1000)
result = {"model": name, "adapter": adapter, "requests": len(times),
          "p50_ms": round(float(np.percentile(times, 50)), 1), "p95_ms": round(float(np.percentile(times, 95)), 1),
          "mean_prompt_tokens": round(float(np.mean([len(p) for p in prompts])), 1)}
Path("results/latency").mkdir(parents=True, exist_ok=True)
Path(f"results/latency/{(adapter or name).replace('/', '__')}.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
