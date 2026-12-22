"""Guards on the generated training files (skipped when the data isn't downloaded)."""
import json
from pathlib import Path

import pandas as pd
import pytest

EXAMPLES = Path("data/shopping_queries_dataset_examples.parquet")


@pytest.mark.skipif(not EXAMPLES.exists(), reason="ESCI data not downloaded")
def test_no_training_file_contains_a_test_query():
    test_queries = set(pd.read_parquet(EXAMPLES, columns=["query"], filters=[("split", "==", "test"), ("product_locale", "==", "us")])["query"])  # our exam is US-only
    for f in Path("data").glob("train_*/*.jsonl"):
        for line in f.open():
            query = json.loads(line)["messages"][1]["content"].split("\n")[0].removeprefix("Query: ")
            assert query not in test_queries, f"{f} contains test query {query!r}"
