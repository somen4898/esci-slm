import report


def test_table_sorts_best_macro_f1_first_and_formats_scores():
    rows = [
        {"name": "Always 'Exact'", "group": "baseline", "accuracy": 0.7098, "macro_f1": 0.2076,
         "invalid": 0.0, "f1": {"E": 0.83, "S": 0.0, "C": 0.0, "I": 0.0}},
        {"name": "Sonnet", "group": "frontier", "accuracy": 0.6556, "macro_f1": 0.5158,
         "invalid": 0.0, "f1": {"E": 0.779, "S": 0.451, "C": 0.278, "I": 0.554}},
    ]
    lines = report.table(rows).splitlines()
    assert lines[0].startswith("| Model |")
    assert lines[2] == "| Sonnet | frontier | **0.52** | 66% | 0.78 | 0.45 | 0.28 | 0.55 | 0% |"
    assert lines[3].startswith("| Always 'Exact' |")
