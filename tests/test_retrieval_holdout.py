import json
from collections import Counter
from pathlib import Path

import pytest

from retrieval_holdout import load_cases, score_holdout, verify_labels


def test_frozen_holdout_has_balanced_unique_cases():
    cases = load_cases(Path("data/retrieval_holdout.jsonl"))
    assert Counter(case["slice"] for case in cases) == {
        "named": 15, "natural": 15, "constraints": 15, "absent": 15,
    }


def test_load_rejects_duplicate_normalized_queries(tmp_path):
    path = tmp_path / "holdout.jsonl"
    cases = [
        {"id": "named-01", "slice": "named", "query": "A  query", "repo": "org/model"},
        {"id": "named-02", "slice": "named", "query": "a query", "repo": "org/other"},
    ]
    path.write_text("".join(json.dumps(case) + "\n" for case in cases))
    with pytest.raises(ValueError, match="Duplicate query"):
        load_cases(path)


def test_check_rejects_unjustified_alternatives_and_unknown_positive_ids():
    docs = [{"id": "org/model", "card_text": "Training\nresults"}]
    case = {"id": "natural-01", "slice": "natural", "evidence": {"org/model": "training results"}}
    assert verify_labels([case], docs) == {"natural-01": ["org/model"]}

    missing = {**case, "evidence": {"org/missing": "training results"}}
    with pytest.raises(ValueError, match="org/missing"):
        verify_labels([missing], docs)
    with pytest.raises(ValueError, match="card evidence"):
        verify_labels([{**case, "evidence": {"org/model": "different"}}], docs)


def test_check_requires_all_hard_constraints_and_excludes_unknown_sizes():
    correct = {"id": "org/small", "pipeline_tag": "translation", "license": "mit", "params": 5,
               "languages": ["fr", "en"]}
    docs = [correct, {**correct, "id": "org/no-size", "params": None},
            {**correct, "id": "org/no-french", "languages": ["en"]},
            {**correct, "id": "org/too-big", "params": 6},
            {**correct, "id": "org/wrong-license", "license": "apache-2.0"}]
    case = {"id": "constraints-01", "slice": "constraints",
            "where": {"task": "translation", "license": "mit", "max_params": 5, "languages": ["fr", "en"]}}
    assert verify_labels([case], docs) == {"constraints-01": ["org/small"]}
    with pytest.raises(ValueError, match="unexpected match"):
        verify_labels([{**case, "slice": "absent"}], docs)


def test_score_counts_labeled_alternatives_and_excludes_absent_queries():
    cases = [{"id": "natural-01", "slice": "natural"}, {"id": "absent-01", "slice": "absent"}]
    labels = {"natural-01": ["org/model", "org/alt"], "absent-01": []}
    metrics = score_holdout(cases, labels, {"natural-01": ["org/wrong", "org/alt"], "absent-01": ["org/wrong"]})
    assert metrics["all_answerable"] == {"queries": 1, "hit_at_1": 0, "hit_at_5": 1, "mrr_at_5": 0.5}
    assert metrics["natural"] == metrics["all_answerable"]
    assert "absent" not in metrics
