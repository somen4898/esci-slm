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


LABELS = {"exact": "E", "substitute": "S", "complement": "C", "irrelevant": "I"}


def parse_label(text: str) -> str | None:
    """Model answer -> ESCI code; None means invalid and is scored as wrong."""
    return LABELS.get(text.strip().lower())


def to_prompt(row) -> str:
    lines = [f"Query: {row['query']}", f"Product: {row['product_title']}"]
    if pd.notna(row["product_brand"]):
        lines.append(f"Brand: {row['product_brand']}")
    return "\n".join(lines)
