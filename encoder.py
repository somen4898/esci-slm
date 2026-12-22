"""Fine-tune ModernBERT-base as a 4-class cross-encoder, score on the fixed eval sample. Usage: python encoder.py <n_train> [natural|capped|balanced]"""
import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import esci

NAME, CODES, EPOCHS, LR, BATCH, MAX_LEN = "answerdotai/ModernBERT-base", "ESCI", 2, 3e-5, 32, 128
smoke = os.environ.get("ENCODER_SMOKE") == "1"  # tiny CPU run to check the pipeline
n_train = int(sys.argv[1])
kind = sys.argv[2] if len(sys.argv) > 2 else "natural"
device = "cpu" if smoke else "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)

train, _, test = esci.split(esci.load())  # test is only used for the final score
train = esci.mix(train, n_train, esci.SHARES[kind]) if kind in esci.SHARES else train.sample(n_train, random_state=0)
rows = esci.exam(test)
if smoke:
    rows = rows.head(50)

tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=4).to(device)


def encode(df):
    text = df.product_title.fillna("") + " " + df.product_brand.fillna("")
    return tok(list(df["query"]), list(text), truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)


opt = torch.optim.AdamW(model.parameters(), lr=LR)
start = time.perf_counter()
model.train()
for epoch in range(EPOCHS):
    shuffled = train.sample(frac=1, random_state=epoch)
    for i in range(0, len(shuffled), BATCH):
        batch = shuffled.iloc[i:i + BATCH]
        y = torch.tensor([CODES.index(c) for c in batch.esci_label], device=device)
        loss = model(**encode(batch), labels=y).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        if (i // BATCH) % 50 == 0:
            print(f"epoch {epoch} step {i // BATCH} loss {loss.item():.3f}", flush=True)
train_seconds = time.perf_counter() - start

model.eval()
start = time.perf_counter()
pred = []
with torch.no_grad():
    for i in range(0, len(rows), 64):
        pred += [CODES[k] for k in model(**encode(rows.iloc[i:i + 64])).logits.argmax(-1).tolist()]
seconds = time.perf_counter() - start
result = {"model": NAME, "adapter": None, "rows": len(rows), "seconds": round(seconds, 1), **esci.score(rows.esci_label, pred),
          "train_seconds": round(train_seconds, 1), "eval_ms_per_row": round(seconds / len(rows) * 1000, 1)}
Path("results").mkdir(exist_ok=True)
stem = f"modernbert_{n_train}" + ("" if kind == "natural" else f"_{kind}")
Path("results/preds").mkdir(parents=True, exist_ok=True)
Path(f"results/preds/{stem}.tsv").write_text("".join(f"{i}\t{p}\n" for i, p in zip(rows.example_id, pred)))
Path(f"results/{stem}.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
