from retrieval_rewrites import collect_responses, compare_query, request_key


def test_combined_search_preserves_raw_repos_and_constraints():
    raw = "Use org/my-model-v2 with Apache-2.0 and under 40M parameters"
    rewrite = "small pretrained text embeddings"
    dense_queries, lexical_queries = [], []

    def dense(query, depth):
        assert depth == 10
        dense_queries.append(query)
        return [query]

    def lexical(query, depth):
        assert depth == 10
        lexical_queries.append(query)
        return ["keyword"]

    results = compare_query(raw, rewrite, dense, lexical)
    assert lexical_queries == [raw, rewrite]
    assert dense_queries == [raw, rewrite, f"{raw}\n{rewrite}"]
    assert results["vector_combined"] == [f"{raw}\n{rewrite}"]
    assert "keyword" in results["hybrid_vector_first_combined"]


def test_missing_or_identical_rewrite_reuses_the_raw_ranking():
    queries = []

    def search(query, _depth):
        queries.append(query)
        return ["raw"]

    results = compare_query("raw", " ", search, search)
    assert results["vector"] == results["vector_rewrite"] == results["vector_combined"]
    assert queries == ["raw", "raw"]


def test_response_cache_resumes_and_keys_by_full_request(tmp_path):
    path = tmp_path / "responses.json"
    first = {"model": "pinned-revision", "input": [{"role": "user", "content": "question"}]}
    second = {**first, "model": "different"}
    calls = []

    def fake(request):
        calls.append(request)
        return {"text": "rewritten", "seconds": 0.1, "input_tokens": 9, "output_tokens": 2}

    cached = collect_responses([first, first], path, fake, workers=1)
    assert list(cached) == [request_key(first)]
    assert calls == [first]
    assert collect_responses([first], path, fake, workers=1) == cached
    collect_responses([second], path, fake, workers=1)
    assert calls == [first, second]
