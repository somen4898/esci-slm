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


def test_score_matches_hand_worked_example():
    # Worked by hand. Per-label F1 = 2*TP / (times predicted + times true):
    # E: 2*2/(2+3)=0.8  S: 2*1/(2+1)=0.667  C: 0/(0+1)=0  I: 2*1/(1+1)=1  -> macro = 0.6167
    gold = ["E", "E", "S", "C", "I", "E"]
    pred = ["E", "S", "S", None, "I", "E"]  # None = invalid answer, must count as wrong
    s = esci.score(gold, pred)
    assert round(s["accuracy"], 4) == 0.6667
    assert round(s["macro_f1"], 4) == 0.6167
    assert round(s["invalid"], 4) == 0.1667


def test_sample_takes_whole_queries_up_to_the_row_budget():
    df = pd.DataFrame({"query_id": [1, 1, 1, 2, 2, 3, 3, 3, 3, 4]})
    s = esci.sample(df, n_rows=5, seed=0)
    assert 0 < len(s) <= 5
    counts = df.query_id.value_counts()
    assert all((s.query_id == q).sum() == counts[q] for q in s.query_id.unique())  # no query cut in half
    assert s.equals(esci.sample(df, n_rows=5, seed=0))  # same seed, same sample


def test_chat_example_ends_with_the_label_word():
    row = pd.Series({"query": "usb c cable", "product_title": "Anker USB-C Cable 6ft", "product_brand": None, "esci_label": "S"})
    m = esci.to_chat(row)["messages"]
    assert [x["role"] for x in m] == ["system", "user", "assistant"]
    assert m[1]["content"] == "Query: usb c cable\nProduct: Anker USB-C Cable 6ft"
    assert m[2]["content"] == "Substitute"
    assert esci.parse_label(m[2]["content"]) == "S"  # what we train on is exactly what we accept


def test_mix_takes_exact_label_shares():
    df = pd.DataFrame({"esci_label": ["E"] * 500 + ["S"] * 200 + ["C"] * 50 + ["I"] * 100})
    picked = esci.mix(df, n=100, shares={"E": 0.4, "S": 0.3, "I": 0.2, "C": 0.1})
    assert picked.esci_label.value_counts().to_dict() == {"E": 40, "S": 30, "I": 20, "C": 10}


def test_gap_interval_is_zero_for_identical_models_and_positive_when_one_is_always_right():
    gold = pd.Series(list("ESCIESCIES"))
    queries = pd.Series([1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    assert esci.gap_interval(gold, gold, gold, queries) == (0.0, 0.0)
    lo, hi = esci.gap_interval(gold, gold, ["E"] * 10, queries)
    assert 0 < lo <= hi
