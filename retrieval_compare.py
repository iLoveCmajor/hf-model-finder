"""Compare two retrieval reports on matched queries and bootstrap by target model."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def paired_retrieval(baseline, challenger, baseline_method, challenger_method, tasks):
    def keyed(rows, method):
        rankings = {(row["document"], row["question"]): row["rankings"][method] for row in rows}
        if len(rankings) != len(rows):
            raise ValueError("Each target and query pair must be unique")
        return rankings

    original = keyed(baseline, baseline_method)
    updated = keyed(challenger, challenger_method)
    if not original or original.keys() != updated.keys():
        raise ValueError("Reports must contain the same queries")

    deltas = defaultdict(list)
    for key, old in original.items():
        target, _ = key
        new = updated[key]
        old_task_hit = bool(old and tasks[old[0]] == tasks[target])
        new_task_hit = bool(new and tasks[new[0]] == tasks[target])
        deltas[target].append([
            int(target in new[:5]) - int(target in old[:5]),
            int(new_task_hit) - int(old_task_hit),
        ])

    groups = list(deltas.values())
    group_totals = np.array([np.sum(group, axis=0) for group in groups])
    group_sizes = np.array([len(group) for group in groups])
    sampled = np.random.default_rng(42).integers(len(groups), size=(2_000, len(groups)))
    bootstrap = group_totals[sampled].sum(axis=1) / group_sizes[sampled].sum(axis=1, keepdims=True)
    intervals = np.percentile(bootstrap, [2.5, 97.5], axis=0)
    per_query = np.concatenate(groups)
    result = {"queries": len(original), "targets": len(groups)}
    for column, metric in enumerate(("hit_at_5", "task_at_1")):
        changes = per_query[:, column]
        result[metric] = {
            "wins": int(np.count_nonzero(changes == 1)),
            "losses": int(np.count_nonzero(changes == -1)),
            "delta": float(changes.mean()),
            "confidence_interval": intervals[:, column].tolist(),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("challenger", type=Path)
    parser.add_argument("--baseline-method", default="vector")
    parser.add_argument("--challenger-method", default="vector")
    parser.add_argument("--documents", type=Path, default=Path("data/models.jsonl"))
    args = parser.parse_args()

    with args.documents.open(encoding="utf-8") as source:
        tasks = {doc["id"]: doc["pipeline_tag"] for line in source if (doc := json.loads(line))}
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))["queries"]
    challenger = json.loads(args.challenger.read_text(encoding="utf-8"))["queries"]
    print(json.dumps(paired_retrieval(baseline, challenger, args.baseline_method, args.challenger_method, tasks)))


if __name__ == "__main__":
    main()
