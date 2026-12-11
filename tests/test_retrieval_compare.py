import pytest

from retrieval_compare import paired_retrieval


def test_paired_retrieval_reports_reversed_outcomes_by_target():
    baseline = [
        {"question": "first", "document": "a", "rankings": {"vector": ["b"]}},
        {"question": "same target", "document": "a", "rankings": {"vector": ["a"]}},
        {"question": "different target", "document": "b", "rankings": {"vector": ["b"]}},
    ]
    challenger = [
        {**baseline[1], "rankings": {"hybrid": ["a"]}},
        {**baseline[2], "rankings": {"hybrid": ["a"]}},
        {**baseline[0], "rankings": {"hybrid": ["a"]}},
    ]

    result = paired_retrieval(baseline, challenger, "vector", "hybrid", {"a": "task-a", "b": "task-b"})
    assert result["targets"] == 2
    assert result["hit_at_5"]["wins"] == 1
    assert result["hit_at_5"]["losses"] == 1
    assert result["hit_at_5"]["delta"] == 0
    assert result["task_at_1"]["confidence_interval"] == [-1.0, 0.5]


def test_paired_retrieval_rejects_mismatched_query_samples():
    row = {"question": "first", "document": "a", "rankings": {"vector": ["a"]}}
    with pytest.raises(ValueError, match="same queries"):
        paired_retrieval([row], [{**row, "question": "different"}], "vector", "vector", {"a": "task"})
