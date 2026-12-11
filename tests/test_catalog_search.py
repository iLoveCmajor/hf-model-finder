from copy import deepcopy
from types import SimpleNamespace

import numpy as np
from minsearch import VectorSearch

from search_backends import CatalogFilters, CatalogSearch, build_keyword_index


def build_catalog():
    wrong = {
        "pipeline_tag": "translation", "license": "mit", "params": 90, "languages": ["en", "fr"],
        "card_text": "English and French translation", "topic_tags": [],
    }
    docs = [{**deepcopy(wrong), "id": f"org/disqualified-{i}"} for i in range(6)]
    docs += [
        {**wrong, "id": "org/unknown-size", "params": None},
        {**wrong, "id": "org/other-task", "params": 20, "pipeline_tag": "text-generation"},
        {**wrong, "id": "org/other-license", "params": 10, "license": "apache-2.0"},
        {**wrong, "id": "org/unverified-language", "params": 40, "languages": []},
        {**wrong, "id": "org/eligible", "params": 50},
    ]
    vectors = np.array([[1.0, 0.0]] * (len(docs) - 1) + [[-1.0, 0.0]])
    vector_index = VectorSearch().fit(vectors, docs)
    embed = SimpleNamespace(encode=lambda _query: np.array([1.0, 0.0]))
    return vector_index, embed, docs


def test_f1_filters_before_top_k_and_keeps_low_similarity_eligible_rows():
    index, embed, _ = build_catalog()
    search = CatalogSearch(index, embed)
    filters = CatalogFilters(task="translation", license="mit", max_params=50, languages=("fr", "en"))

    assert "org/eligible" not in {doc["id"] for doc in search.search("translate", 5)}
    assert [doc["id"] for doc in search.search("translate", 5, filters=filters)] == ["org/eligible"]


def test_f1_filtered_hybrid_never_reintroduces_a_lexical_constraint_violation():
    index, embed, docs = build_catalog()
    search = CatalogSearch(index, embed, keyword_index=build_keyword_index(docs))
    filters = CatalogFilters(task="translation", license="mit", max_params=50, languages=("fr", "en"))

    assert [doc["id"] for doc in search.search("English and French translation", filters=filters)] == ["org/eligible"]


def test_f2_empty_filter_match_returns_without_embedding():
    index, _, _ = build_catalog()

    def should_not_encode(_query):
        raise AssertionError("Nothing is eligible, so no embedding is needed")

    search = CatalogSearch(index, SimpleNamespace(encode=should_not_encode))
    assert search.search("translate", filters=CatalogFilters(license="bsd-3-clause")) == []
