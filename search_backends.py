from dataclasses import dataclass

import numpy as np
from minsearch import Index

KEYWORD_FIELDS = ["id_text", "task_text", "tags_text", "languages_text", "card_text"]


def build_keyword_index(documents):
    rows = []
    for doc in documents:
        model_id = doc["id"].replace("/", " ").replace("-", " ").replace("_", " ").replace(".", " ")
        rows.append({
            **doc,
            "id_text": model_id,
            "task_text": doc["pipeline_tag"].replace("-", " "),
            "tags_text": " ".join(doc.get("topic_tags") or ()),
            "languages_text": " ".join(doc.get("languages") or ()),
        })
    return Index(text_fields=KEYWORD_FIELDS, keyword_fields=["id"]).fit(rows)


def fuse_rankings(keyword_ids, vector_ids, *, tie_break, limit=5, k=60):
    """Fuse two rankings, using the selected backend's order for equal scores."""
    rankings = {"keyword": (keyword_ids, vector_ids), "vector": (vector_ids, keyword_ids)}
    scores = {}
    for ranking in rankings[tie_break]:
        for rank, model_id in enumerate(ranking, start=1):
            scores[model_id] = scores.get(model_id, 0.0) + 1 / (k + rank)

    # Python's stable sort preserves insertion order when scores are equal.
    return sorted(scores, key=scores.__getitem__, reverse=True)[:limit]


class VectorIndexAdapter:
    """Bridges VectorSearch (which takes an embedded query vector) to
    RAGBase's expected `.search(query, num_results)` interface (which
    passes a plain string query)."""

    def __init__(self, vindex, embed):
        self.vindex = vindex
        self.embed = embed

    def search(self, query, num_results=5):
        query_vector = self.embed.encode(query)
        return self.vindex.search(query_vector, num_results=num_results)


@dataclass(frozen=True)
class CatalogFilters:
    task: str | None = None
    license: str | None = None
    max_params: int | None = None
    languages: tuple[str, ...] = ()

    def __bool__(self):
        return bool(self.task or self.license or self.languages or self.max_params is not None)

    def matches(self, doc):
        if self.task and doc.get("pipeline_tag") != self.task:
            return False
        if self.license and doc.get("license") != self.license:
            return False
        params = doc.get("params")
        if self.max_params is not None and (params is None or not params <= self.max_params):
            return False
        return set(self.languages).issubset(doc.get("languages") or ())


class CatalogSearch(VectorIndexAdapter):
    """Shared local retrieval over the catalog, with optional metadata eligibility."""

    def __init__(self, vindex, embed, *, keyword_index=None, query_prefix=""):
        super().__init__(vindex, embed)
        self.keyword_index = keyword_index
        self.query_prefix = query_prefix
        self.by_id = {doc["id"]: doc for doc in vindex.docs}

    def _filtered_dense(self, query_vector, eligible, depth):
        # Embedder outputs are normalized, so dot product preserves cosine order.
        scores = self.vindex.vectors[eligible] @ query_vector
        ranked = eligible[np.argsort(-scores, kind="stable")[:depth]]
        return [self.vindex.docs[i] for i in ranked]

    def search(self, query, num_results=5, *, filters=None):
        eligible = None
        keyword_filters = None
        if filters:
            eligible = np.array([i for i, doc in enumerate(self.vindex.docs) if filters.matches(doc)], dtype=int)
            if not eligible.size:
                return []
            keyword_filters = {"id": [self.vindex.docs[i]["id"] for i in eligible]}

        depth = num_results if self.keyword_index is None else max(num_results, 10)
        query_vector = self.embed.encode(self.query_prefix + query)
        if eligible is None:
            dense = self.vindex.search(query_vector, num_results=depth)
        else:
            dense = self._filtered_dense(query_vector, eligible, depth)
        if self.keyword_index is None:
            return dense

        lexical = self.keyword_index.search(query, filter_dict=keyword_filters, num_results=depth)
        ids = fuse_rankings(
            [doc["id"] for doc in lexical], [doc["id"] for doc in dense], tie_break="vector", limit=num_results,
        )
        return [self.by_id[model_id] for model_id in ids]
