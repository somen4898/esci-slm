"""Error analysis from results/preds/*.tsv: confusion matrices and examples where two models disagree.
Usage: python errors.py <stem> [<stem> ...]   (writes results/ERRORS.md; the first two stems are compared row by row)"""
import sys
from pathlib import Path

import pandas as pd

import esci

ORDER = list("ESCI")
rows = esci.exam(esci.split(esci.load())[2]).set_index("example_id")
preds = {s: pd.read_csv(f"results/preds/{s}.tsv", sep="\t", header=None, index_col=0).iloc[:, 0] for s in sys.argv[1:]}
out = ["# Error analysis", "", "Rows are Amazon's label, columns are the model's answer. The diagonal is correct.", ""]
for stem, p in preds.items():
    m = pd.crosstab(rows.esci_label, p.reindex(rows.index)).reindex(index=ORDER, columns=ORDER + ["invalid"], fill_value=0)
    out += [f"## {stem}", "", m.to_markdown(), ""]
first, *others = preds
out += ["## Is the gap real?", "", "Macro-F1 gap, with a 95% interval from resampling whole queries 1,000 times. "
        "An interval that includes 0 means the exam can't tell the two apart.", "",
        "| Comparison | Gap | 95% interval |", "|---|---|---|"]
for o in others:
    a, b = preds[first].reindex(rows.index), preds[o].reindex(rows.index)
    gap = esci.score(rows.esci_label, a)["macro_f1"] - esci.score(rows.esci_label, b)["macro_f1"]
    out.append(f"| {first} − {o} | {gap:+.3f} | {esci.gap_interval(rows.esci_label, a, b, rows.query_id)} |")
out.append("")
if len(preds) >= 2:
    a, b = list(preds)[:2]
    df = rows.assign(**{a: preds[a], b: preds[b]})
    for label, mask in [(f"{a} right, {b} wrong", (df[a] == df.esci_label) & (df[b] != df.esci_label)),
                        (f"{b} right, {a} wrong", (df[b] == df.esci_label) & (df[a] != df.esci_label))]:
        ex = df[mask].sample(min(8, mask.sum()), random_state=0)
        out += [f"## {label} ({mask.sum()} rows, 8 shown)", "",
                ex[["query", "product_title", "esci_label", a, b]].assign(product_title=ex.product_title.str[:70].str.replace("|", "/")).to_markdown(index=False), ""]
Path("results/ERRORS.md").write_text("\n".join(out))
print("\n".join(out))
