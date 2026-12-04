"""Check hand-written HF queries against the pinned snapshot."""

import argparse
import json
from pathlib import Path

HOLDOUT_PATH = Path("data/retrieval_holdout.jsonl")
SLICE_LABELS = {
    "named": {"repo"},
    "natural": {"evidence"},
    "constraints": {"where"},
    "absent": {"repo", "where"},
}
CONSTRAINT_FIELDS = {"task", "license", "max_params", "languages"}


def normalized(text):
    return " ".join(text.casefold().split())


def load_cases(path):
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    seen_ids, seen_queries = set(), set()
    for case in cases:
        case_id = case["id"]
        query = normalized(case["query"])
        if not case_id or case_id in seen_ids:
            raise ValueError(f"Duplicate or empty case ID: {case_id}")
        if not query or query in seen_queries:
            raise ValueError(f"Duplicate query or empty query at {case_id}")
        group = case["slice"]
        label_fields = case.keys() - {"id", "slice", "query"}
        if len(label_fields) != 1 or not label_fields <= SLICE_LABELS.get(group, set()):
            raise ValueError(f"{case_id}: expected exactly one label allowed for {group}")
        if "where" in case:
            where = case["where"]
            if not where.get("task") or where.keys() - CONSTRAINT_FIELDS:
                raise ValueError(f"{case_id}: metadata conditions require a task and supported fields")
        seen_ids.add(case_id)
        seen_queries.add(query)
    if not cases:
        raise ValueError("Holdout has no queries")
    return cases


def matches_metadata(doc, where):
    if doc.get("pipeline_tag") != where["task"]:
        return False
    if "license" in where and doc.get("license") != where["license"]:
        return False
    params = doc.get("params")
    if "max_params" in where and (params is None or params > where["max_params"]):
        return False
    return set(where.get("languages", ())).issubset(doc.get("languages") or ())


def verify_labels(cases, documents):
    by_id = {doc["id"]: doc for doc in documents}
    labels = {}
    for case in cases:
        case_id = case["id"]
        if "repo" in case:
            model_ids = [case["repo"]] if case["repo"] in by_id else []
        elif "where" in case:
            model_ids = [doc["id"] for doc in documents if matches_metadata(doc, case["where"])]
        else:
            model_ids = list(case["evidence"])
            for model_id, phrase in case["evidence"].items():
                if model_id not in by_id:
                    raise ValueError(f"{case_id}: unknown model {model_id}")
                if not normalized(phrase) or normalized(phrase) not in normalized(by_id[model_id]["card_text"]):
                    raise ValueError(f"{case_id}: missing card evidence for {model_id}")

        if case["slice"] == "absent" and model_ids:
            raise ValueError(f"{case_id}: unexpected match: {', '.join(model_ids)}")
        if case["slice"] != "absent" and not model_ids:
            raise ValueError(f"{case_id}: no verified match for {case.get('repo', case.get('where', case_id))}")
        labels[case_id] = model_ids
    return labels


def score_holdout(cases, labels, rankings):
    ranks_by_slice = {}
    for case in cases:
        case_id = case["id"]
        acceptable = set(labels[case_id])
        if not acceptable:
            continue
        rank = next((i for i, model_id in enumerate(rankings[case_id][:5], 1) if model_id in acceptable), None)
        ranks_by_slice.setdefault(case["slice"], []).append(rank)

    all_ranks = [rank for ranks in ranks_by_slice.values() for rank in ranks]
    metrics = {}
    for group, ranks in {"all_answerable": all_ranks, **ranks_by_slice}.items():
        if ranks:
            metrics[group] = {
                "queries": len(ranks),
                "hit_at_1": ranks.count(1),
                "hit_at_5": sum(rank is not None for rank in ranks),
                "mrr_at_5": sum(1 / rank for rank in ranks if rank is not None) / len(ranks),
            }
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=Path, default=Path("data/models.jsonl"))
    parser.add_argument("--holdout", type=Path, default=HOLDOUT_PATH)
    args = parser.parse_args()

    cases = load_cases(args.holdout)
    with args.documents.open(encoding="utf-8") as source:
        labels = verify_labels(cases, [json.loads(line) for line in source])
    absent = sum(not ids for ids in labels.values())
    print(f"Verified {len(labels)} cases: {len(labels) - absent} answerable and {absent} absent.")


if __name__ == "__main__":
    main()
