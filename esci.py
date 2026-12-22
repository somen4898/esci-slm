import numpy as np
import pandas as pd


def load(data_dir: str = "data", locale: str = "us") -> pd.DataFrame:
    """ESCI large version (the official 4-class task), one locale, joined with product title and brand."""
    examples = pd.read_parquet(f"{data_dir}/shopping_queries_dataset_examples.parquet",
                               filters=[("large_version", "==", 1), ("product_locale", "==", locale)])
    products = pd.read_parquet(f"{data_dir}/shopping_queries_dataset_products.parquet",
                               columns=["product_id", "product_locale", "product_title", "product_brand"],
                               filters=[("product_locale", "==", locale)])
    return examples.merge(products, on=["product_locale", "product_id"], how="left")


def split(df: pd.DataFrame, val_frac: float = 0.1, seed: int = 0):
    """Official test split stays untouched; validation is carved from train by whole queries."""
    test = df[df.split == "test"]
    train = df[(df.split == "train") & ~df.query_id.isin(test.query_id)]
    queries = train.query_id.unique()
    n_val = round(len(queries) * val_frac)
    val_ids = np.random.default_rng(seed).choice(queries, n_val, replace=False)
    is_val = train.query_id.isin(val_ids)
    return train[~is_val], train[is_val], test


SYSTEM = """Judge how well a product matches a shopper's search query. Answer with exactly one word:
Exact: relevant and meets every specification in the query.
Substitute: misses some part of the query but could do the same job.
Complement: doesn't meet the query but is used together with a matching product.
Irrelevant: unrelated, or misses a central part of the query."""

LABELS = {"exact": "E", "substitute": "S", "complement": "C", "irrelevant": "I"}


def parse_label(text: str) -> str | None:
    """Model answer -> ESCI code; None means invalid and is scored as wrong."""
    return LABELS.get(text.strip().lower())


def to_prompt(row) -> str:
    lines = [f"Query: {row['query']}", f"Product: {row['product_title']}"]
    if pd.notna(row["product_brand"]):
        lines.append(f"Brand: {row['product_brand']}")
    return "\n".join(lines)


def score(gold, pred) -> dict:
    """Accuracy, macro-F1 over E/S/C/I, and share of invalid (None) answers. Invalid counts as wrong."""
    gold, pred = pd.Series(list(gold)), pd.Series(list(pred))
    f1 = {}
    for label in "ESCI":
        tp = ((pred == label) & (gold == label)).sum()
        seen = (pred == label).sum() + (gold == label).sum()
        f1[label] = float(2 * tp / seen) if seen else 0.0  # F1 = 2TP / (2TP + FP + FN)
    return {"accuracy": float((pred == gold).mean()), "macro_f1": sum(f1.values()) / 4,
            "invalid": float(pred.isna().mean()), "f1": f1}


def sample(df: pd.DataFrame, n_rows: int, seed: int = 0) -> pd.DataFrame:
    """Random whole queries, added until the next one would exceed n_rows. Fixed seed = same sample every run."""
    sizes = df.query_id.value_counts().sample(frac=1, random_state=seed)
    keep = sizes[sizes.cumsum() <= n_rows].index
    return df[df.query_id.isin(keep)]


def exam(df: pd.DataFrame) -> pd.DataFrame:
    """The fixed exam every model takes. Pass the val split to choose settings, the test split to report."""
    return sample(df, n_rows=2000, seed=0)


def messages(row) -> list:
    """The input every model sees, identical in training and scoring: instruction, then query and product."""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": to_prompt(row)}]


def to_chat(row) -> dict:
    """One training example in mlx-lm's chat format; the assistant turn is the answer we teach."""
    word = {code: w for w, code in LABELS.items()}[row["esci_label"]].capitalize()
    return {"messages": messages(row) + [{"role": "assistant", "content": word}]}


SHARES = {"balanced": {"E": .25, "S": .25, "C": .25, "I": .25}, "capped": {"E": .4, "S": .3, "I": .2, "C": .1}}


def mix(df: pd.DataFrame, n: int, shares: dict, seed: int = 0) -> pd.DataFrame:
    """n rows with the given label shares (e.g. {"E": 0.4, ...}), shuffled."""
    parts = [df[df.esci_label == label].sample(round(n * share), random_state=seed) for label, share in shares.items()]
    return pd.concat(parts).sample(frac=1, random_state=seed)


def gap_interval(gold, pred_a, pred_b, query_ids, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% interval for macro-F1(a) - macro-F1(b), resampling whole queries (rows of one query move together)."""
    gold, a, b = (np.asarray(list(x), dtype=object) for x in (gold, pred_a, pred_b))
    groups = list(pd.Series(range(len(gold))).groupby(list(query_ids)).indices.values())
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        gaps.append(score(gold[idx], a[idx])["macro_f1"] - score(gold[idx], b[idx])["macro_f1"])
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return round(float(lo), 3), round(float(hi), 3)
