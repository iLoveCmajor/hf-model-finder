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


def test_frozen_answers_and_finalists_cover_all_evaluation_cases():
    import json
    from pathlib import Path

    from evaluate_answers import prepare_setting
    from retrieval_holdout import HOLDOUT_PATH, load_cases
    from retrieval_rewrites import EVAL_MODEL

    cases = load_cases(HOLDOUT_PATH)
    rankings = Path("data/benchmark_finalists.json")
    model_ids = {
        model_id
        for settings in json.loads(rankings.read_text())["holdout_rankings"].values()
        for candidates in settings.values()
        for model_id in candidates
    }
    docs = {model_id: {"id": model_id, "pipeline_tag": "test", "card_text": ""} for model_id in model_ids}
    for method in ("shipped", "minilm-card", "hybrid"):
        setting = prepare_setting(rankings, method, cases, docs)
        assert len(setting) == 60
        assert all(0 < len(row["candidates"]) <= 5 for row in setting.values())

    cache = json.loads(Path("data/benchmark_answers.json").read_text())
    assert len(cache) == 180
    assert all(row["model"] == EVAL_MODEL and row["output_tokens"] > 0 for row in cache.values())
