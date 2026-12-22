"""Write mlx-lm training files. Usage: python prepare.py <n_train> [balanced]"""
import json
import sys
from pathlib import Path

import esci

n = int(sys.argv[1])
balanced = "balanced" in sys.argv
out = Path(f"data/train_{n}" + ("_balanced" if balanced else ""))
train, val, _ = esci.split(esci.load())  # test split is never touched here
out.mkdir(parents=True, exist_ok=True)
for name, part in [("train", (train.groupby("esci_label").sample(n // 4, random_state=0).sample(frac=1, random_state=0) if balanced else train.sample(n, random_state=0))), ("valid", val.sample(500, random_state=0))]:
    (out / f"{name}.jsonl").write_text("".join(json.dumps(esci.to_chat(r)) + "\n" for _, r in part.iterrows()))
print(out, {p.name: sum(1 for _ in p.open()) for p in out.glob("*.jsonl")})
