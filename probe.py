"""Diagnostic: label probabilities on 200 eval rows. Usage: python probe.py <mlx model> [adapter dir ...]"""
import sys

import mlx.core as mx
import numpy as np
from mlx_lm import load

import esci

rows = esci.sample(esci.split(esci.load())[2], n_rows=2000, seed=0).sample(200, random_state=0)
for adapter in sys.argv[2:] or [None]:
    model, tok = load(sys.argv[1], adapter_path=adapter or None)
    ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("Exact", "Substitute", "Complement", "Irrelevant")]
    assert len(set(ids)) == 4, "label words must start with distinct tokens"
    probs = []
    for _, r in rows.iterrows():
        t = tok.apply_chat_template([{"role": "system", "content": esci.SYSTEM}, {"role": "user", "content": esci.to_prompt(r)}],
                                    add_generation_prompt=True, enable_thinking=False)
        p = mx.softmax(model(mx.array([t]))[0, -1].astype(mx.float32))
        probs.append(np.array(p[mx.array(ids)]))
    p = np.array(probs)
    picks = dict(zip("ESCI", np.bincount(p.argmax(1), minlength=4)))
    print(f"{adapter or 'untuned':40} picks={picks} mean P(E,S,C,I)={p.mean(0).round(2)} "
          f"row-to-row spread={p.std(0).round(3)} mass on labels={p.sum(1).mean():.2f}")
