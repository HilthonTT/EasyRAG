from easyrag.evaluation import contains_answer, exact_match, hit_rate, token_f1


def test_exact_match_normalizes() -> None:
    assert exact_match("The Paris.", ["paris"]) == 1.0
    assert exact_match("Berlin", ["paris"]) == 0.0


def test_token_f1_partial_overlap() -> None:
    assert 0.0 < token_f1("Paris France", ["Paris"]) < 1.0


def test_hit_rate() -> None:
    assert hit_rate(["a", "b"], ["b"]) == 1.0
    assert hit_rate(["a"], ["c"]) == 0.0


def test_recall_at_k_zero() -> None:
    from easyrag.evaluation import recall_at_k

    assert recall_at_k(["a"], ["a"], k=0) == 0.0
    assert recall_at_k(["a"], ["a"]) == 1.0


def test_contains_answer_ignores_references_that_normalize_to_nothing() -> None:
    assert contains_answer("xyz", ["The", "."]) == 0.0
    assert contains_answer("It is Paris.", ["The", "Paris"]) == 1.0


def test_contains_answer_matches_whole_words() -> None:
    assert contains_answer("It takes 300 days.", ["30"]) == 0.0
    assert contains_answer("I don't know.", ["No"]) == 0.0
    assert contains_answer("It costs 1,200 euros.", ["200"]) == 0.0
    assert contains_answer("No, it does not.", ["No"]) == 1.0
    assert contains_answer("A 16-week leave", ["16", "x"]) == 1.0
    assert contains_answer("€1,200/month", ["€1,200"]) == 1.0
    assert contains_answer("Offices: Ghent/Lisbon", ["Lisbon"]) == 1.0
