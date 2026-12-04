from evaluate_answers import check_answer, compare_decisions


def test_answer_must_select_retrieved_model_with_verified_evidence():
    assert check_answer("Good model.\nANSWER: org/valid", ["org/valid"], ["org/valid"], "natural") == "match"
    assert check_answer("Good model.\nANSWER: org/valid", ["org/other"], ["org/valid"], "natural") == "invalid_id"
    assert check_answer("Good model.\nANSWER: org/other", ["org/other"], ["org/valid"], "natural") == "unlabeled"
    assert check_answer("Good model.\nANSWER: org/other", ["org/other"], ["org/valid"], "constraints") == "miss"


def test_answer_check_distinguishes_abstention_and_forced_pick():
    assert check_answer("No matching model.", ["org/other"], [], "absent") == "declined"
    assert check_answer("Closest candidate.\nANSWER: org/other", ["org/other"], [], "absent") == "forced_pick"


def test_paired_outcomes_count_only_answerable_cases():
    baseline = {"a": "miss", "b": "match", "c": "forced_pick", "d": "match"}
    trial = {"a": "match", "b": "miss", "c": "declined", "d": "match"}
    assert compare_decisions(["a", "b", "d"], baseline, trial) == {"wins": 1, "losses": 1, "ties": 1}
