import json

import pytest

from retrieval_eval import evaluate_retrieval, fuse_rankings, load_queries, main


def test_r2_fusion_uses_selected_backend_for_exact_ties():
    keyword = ["keyword", "shared"]
    vector = ["vector", "shared"]

    assert fuse_rankings(keyword, vector, tie_break="keyword") == ["shared", "keyword", "vector"]
    assert fuse_rankings(keyword, vector, tie_break="vector") == ["shared", "vector", "keyword"]


def test_r2_fusion_uses_candidate_pool_beyond_output_length():
    assert fuse_rankings(["keyword", "shared"], ["vector", "shared"], tie_break="vector", limit=1) == ["shared"]


def test_r1_rejects_queries_with_targets_missing_from_the_corpus(tmp_path):
    labels = tmp_path / "queries.csv"
    labels.write_text("question,document\nfind a model,org/missing\n")

    with pytest.raises(ValueError, match="org/missing"):
        load_queries(labels, {"org/present": "feature-extraction"})


def test_r3_metrics_include_empty_rankings_and_keep_per_query_ids():
    tasks = {"target": "translation", "alternate": "translation", "other": "fill-mask"}
    queries = [
        {"question": "first", "document": "target"},
        {"question": "empty", "document": "target"},
    ]
    rankings = {
        "first": {"keyword": ["other", "target"], "vector": ["alternate", "target"]},
        "empty": {"keyword": [], "vector": []},
    }

    def search(backend):
        def get_ids(question, depth):
            assert depth == 10
            return rankings[question][backend]

        return get_ids

    report = evaluate_retrieval(queries, tasks, search("keyword"), search("vector"))

    assert report["metrics"]["vector"] == {
        "queries": 2,
        "hit_at_5": 1,
        "mrr_at_5": 0.25,
        "task_hit_at_5": 1,
        "task_at_1": 1,
    }
    assert report["metrics"]["keyword"]["task_at_1"] == 0
    assert report["queries"][0]["rankings"]["hybrid_vector_first"] == ["target", "alternate", "other"]
    assert report["queries"][1]["rankings"]["vector"] == []


def test_r3_cli_writes_results_using_the_local_index(tmp_path, monkeypatch, capsys):
    import numpy as np

    import retrieval_eval

    documents = tmp_path / "models.jsonl"
    documents.write_text(json.dumps({
        "id": "org/translator",
        "pipeline_tag": "translation",
        "topic_tags": [],
        "languages": [],
        "card_text": "Translates text",
        "embed_text": "Translate text",
    }) + "\n")
    labels = tmp_path / "queries.csv"
    labels.write_text("question,document\ntranslate text,org/translator\n")
    output = tmp_path / "results.json"

    class FakeEmbedder:
        def __init__(self, path):
            self.path = str(path)

        def encode_batch(self, texts):
            return np.ones((len(texts), 2))

        def encode(self, text):
            return self.encode_batch([text])[0]

    monkeypatch.setattr(retrieval_eval, "Embedder", FakeEmbedder)
    main([
        "--documents", str(documents),
        "--ground-truth", str(labels),
        "--cache", str(tmp_path / "matrix.npy"),
        "--output", str(output),
    ])

    assert "hybrid_vector_first" in capsys.readouterr().out
    report = json.loads(output.read_text())
    assert report["metrics"]["vector"]["hit_at_5"] == 1
    assert report["queries"][0]["rankings"]["vector"] == ["org/translator"]
