import pandas as pd

import esci


def test_split_keeps_each_query_in_exactly_one_split():
    # 5 train queries (several product rows each) + 1 official test query
    df = pd.DataFrame({"query_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 6],
                       "split": ["train"] * 9 + ["test"] * 2})
    train, val, test = esci.split(df, val_frac=0.4, seed=0)
    ids = [set(part.query_id) for part in (train, val, test)]
    assert ids[0].isdisjoint(ids[1]) and ids[0].isdisjoint(ids[2]) and ids[1].isdisjoint(ids[2])
    assert ids[2] == {6}  # official test split is used untouched
    assert len(ids[1]) == 2  # 40% of the 5 train queries
    assert len(train) + len(val) + len(test) == len(df)  # no row lost or duplicated


def test_prompt_shows_query_title_and_brand():
    row = pd.Series({"query": "running shoes men", "product_title": "Nike Air Zoom Pegasus 40", "product_brand": "Nike"})
    assert esci.to_prompt(row) == "Query: running shoes men\nProduct: Nike Air Zoom Pegasus 40\nBrand: Nike"


def test_prompt_skips_missing_brand():
    row = pd.Series({"query": "usb c cable", "product_title": "Anker USB-C Cable 6ft", "product_brand": None})
    assert esci.to_prompt(row) == "Query: usb c cable\nProduct: Anker USB-C Cable 6ft"


def test_parse_label_maps_clean_answers_to_esci_codes():
    assert [esci.parse_label(t) for t in ["Exact", " substitute\n", "COMPLEMENT", "Irrelevant"]] == ["E", "S", "C", "I"]


def test_parse_label_rejects_anything_else():
    assert [esci.parse_label(t) for t in ["Exact match", "Maybe", "", "E"]] == [None, None, None, None]


def test_split_drops_train_rows_of_queries_that_are_also_in_official_test():
    # ESCI's official split has this flaw: query "piano" has 3 train rows and 31 test rows
    df = pd.DataFrame({"query_id": [1, 1, 2, 2, 2], "split": ["train", "train", "train", "test", "test"]})
    train, val, test = esci.split(df, val_frac=0, seed=0)
    assert set(train.query_id) == {1} and val.empty
    assert len(test) == 2  # test keeps all its rows
