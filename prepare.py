"""Write mlx-lm training files. Usage: python prepare.py <n_train> [natural|balanced|capped]"""
import json
import sys
from pathlib import Path

import esci

n = int(sys.argv[1])
kind = sys.argv[2] if len(sys.argv) > 2 else "natural"
out = Path(f"data/train_{n}" + ("" if kind == "natural" else f"_{kind}"))
train, val, _ = esci.split(esci.load())  # test split is never touched here
out.mkdir(parents=True, exist_ok=True)
for name, part in [("train", (esci.mix(train, n, esci.SHARES[kind]) if kind in esci.SHARES else train.sample(n, random_state=0))), ("valid", val.sample(500, random_state=0))]:
    (out / f"{name}.jsonl").write_text("".join(json.dumps(esci.to_chat(r)) + "\n" for _, r in part.iterrows()))
print(out, {p.name: sum(1 for _ in p.open()) for p in out.glob("*.jsonl")})
