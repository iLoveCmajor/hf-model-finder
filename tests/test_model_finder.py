from types import SimpleNamespace

from model_finder import ModelFinder, Recommendation
from search_backends import CatalogFilters

DOC = {"id": "org/translator", "pipeline_tag": "translation", "card_text": "Translates between English and French."}


class Search:
    def __init__(self, candidates):
        self.candidates = candidates
        self.calls = []

    def search(self, query, *, filters):
        self.calls.append((query, filters))
        return self.candidates


def fake_client(model_id):
    def parse(**kwargs):
        assert kwargs["text_format"] is Recommendation
        assert kwargs["input"][-1]["role"] == "user"
        return SimpleNamespace(output_parsed=Recommendation(model_id=model_id, reason="Test evidence."))

    return SimpleNamespace(responses=SimpleNamespace(parse=parse))


def test_f2_empty_result_requires_no_provider_and_explains_filters():
    filters = CatalogFilters(task="translation", max_params=25_000_000)
    search = Search([])
    result, candidates = ModelFinder(index=search, llm_client=None).find("French translator", filters)
    assert not candidates
    assert result.model_id is None
    assert "translation" in result.reason
    assert "25M" in result.reason
    assert search.calls == [("French translator", filters)]


def test_f3_rejects_non_candidate_ids_and_allows_explicit_decline():
    search = Search([DOC])
    filters = CatalogFilters()
    for model_id in ("org/hallucinated", None):
        result, candidates = ModelFinder(index=search, llm_client=fake_client(model_id)).find("query", filters)
        assert result.model_id is None
        assert candidates == [DOC]
        assert "ANSWER:" not in result.as_text()


def test_f4_validated_recommendation_keeps_stable_dashboard_format():
    result, _ = ModelFinder(index=Search([DOC]), llm_client=fake_client(DOC["id"])).find("query", CatalogFilters())
    assert result.model_id == DOC["id"]
    assert result.as_text().endswith("ANSWER: org/translator")
