"""Run the Hugging Face retrieval benchmark without calling an LLM."""

import argparse
import csv
import json
from pathlib import Path

from minsearch import Index, VectorSearch

from embedder import Embedder
from embedding_cache import load_or_build

RESULT_DEPTH = 5
FUSION_DEPTH = 10
KEYWORD_FIELDS = ["id_text", "task_text", "tags_text", "languages_text", "card_text"]


def build_keyword_index(documents):
    rows = []
    for doc in documents:
        model_id = doc["id"].replace("/", " ").replace("-", " ").replace("_", " ").replace(".", " ")
        rows.append({
            **doc,
            "id_text": model_id,
            "task_text": doc["pipeline_tag"].replace("-", " "),
            "tags_text": " ".join(doc["topic_tags"]),
            "languages_text": " ".join(doc["languages"]),
        })
    return Index(text_fields=KEYWORD_FIELDS).fit(rows)


def fuse_rankings(keyword_ids, vector_ids, *, tie_break, limit=RESULT_DEPTH, k=60):
    """Fuse two rankings, using the selected backend's order for equal scores."""
    rankings = {"keyword": (keyword_ids, vector_ids), "vector": (vector_ids, keyword_ids)}
    scores = {}
    for ranking in rankings[tie_break]:
        for rank, model_id in enumerate(ranking, start=1):
            scores[model_id] = scores.get(model_id, 0.0) + 1 / (k + rank)

    # Python's stable sort preserves insertion order when scores are equal.
    return sorted(scores, key=scores.__getitem__, reverse=True)[:limit]


def load_queries(path, tasks_by_id):
    with path.open(encoding="utf-8", newline="") as source:
        queries = list(csv.DictReader(source))
    if not queries or any(not q.get("question") or not q.get("document") for q in queries):
        raise ValueError("Ground truth must contain at least one query and nonempty question and document fields.")
    missing = sorted({q["document"] for q in queries} - tasks_by_id.keys())
    if missing:
        raise ValueError(f"Ground truth targets absent from corpus: {', '.join(missing)}. Use the pinned HF snapshot.")
    return queries


def score_rankings(rows, tasks_by_id, method):
    hit_at_5 = task_hit_at_5 = task_at_1 = 0
    reciprocal_rank = 0.0
    for row in rows:
        target = row["document"]
        ranking = row["rankings"][method]
        if target in ranking:
            hit_at_5 += 1
            reciprocal_rank += 1 / (ranking.index(target) + 1)
        task = tasks_by_id[target]
        ranked_tasks = [tasks_by_id[model_id] for model_id in ranking]
        task_hit_at_5 += task in ranked_tasks
        task_at_1 += bool(ranked_tasks and ranked_tasks[0] == task)
    return {
        "queries": len(rows),
        "hit_at_5": hit_at_5,
        "mrr_at_5": reciprocal_rank / len(rows),
        "task_hit_at_5": task_hit_at_5,
        "task_at_1": task_at_1,
    }


def evaluate_retrieval(queries, tasks_by_id, keyword_search, vector_search):
    rows = []
    for query in queries:
        question = query["question"]
        keyword = keyword_search(question, FUSION_DEPTH)
        vector = vector_search(question, FUSION_DEPTH)
        rows.append({
            **query,
            "rankings": {
                "keyword": keyword[:RESULT_DEPTH],
                "vector": vector[:RESULT_DEPTH],
                "hybrid_keyword_first": fuse_rankings(keyword, vector, tie_break="keyword"),
                "hybrid_vector_first": fuse_rankings(keyword, vector, tie_break="vector"),
            },
        })
    metrics = {method: score_rankings(rows, tasks_by_id, method) for method in rows[0]["rankings"]}
    return {"metrics": metrics, "queries": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=Path, default=Path("data/models.jsonl"))
    parser.add_argument("--ground-truth", type=Path, default=Path("data/ground_truth.csv"))
    parser.add_argument("--embedder", type=Path, default=Path("models/Xenova/all-MiniLM-L6-v2"))
    parser.add_argument("--cache", type=Path, default=Path("data/model_embeddings.npy"))
    parser.add_argument("--output", type=Path, help="Write metrics and per-query rankings as JSON.")
    args = parser.parse_args(argv)

    try:
        with args.documents.open(encoding="utf-8") as source:
            documents = [json.loads(line) for line in source]
        tasks_by_id = {doc["id"]: doc["pipeline_tag"] for doc in documents}
        queries = load_queries(args.ground_truth, tasks_by_id)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    keyword_index = build_keyword_index(documents)
    embedder = Embedder(args.embedder)
    vectors = load_or_build([doc["embed_text"] for doc in documents], embedder, str(args.cache))
    vector_index = VectorSearch().fit(vectors, documents)

    def keyword_search(question, depth):
        return [doc["id"] for doc in keyword_index.search(question, num_results=depth)]

    def vector_search(question, depth):
        # Match the notebook and app's single-query inference path.
        query_vector = embedder.encode(question)
        return [doc["id"] for doc in vector_index.search(query_vector, num_results=depth)]

    report = evaluate_retrieval(queries, tasks_by_id, keyword_search, vector_search)
    print(f"{'Method':<23} {'Hit@5':>7} {'MRR@5':>7} {'Task hit@5':>11} {'Task@1':>7}")
    for method, metrics in report["metrics"].items():
        n = metrics["queries"]
        print(f"{method:<23} {metrics['hit_at_5'] / n:>7.3f} {metrics['mrr_at_5']:>7.3f}"
              f" {metrics['task_hit_at_5'] / n:>11.3f} {metrics['task_at_1'] / n:>7.3f}")
    if args.output is not None:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
