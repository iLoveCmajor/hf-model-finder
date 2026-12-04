"""Verify the shipped answer prompt on paired retrieval settings."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError, OpenAI

from rag_helper import RAGBase, parse_answer
from retrieval_holdout import HOLDOUT_PATH, load_cases, verify_labels
from retrieval_rewrites import EVAL_MODEL, api_call, collect_responses, request_key, response_performance


def check_answer(answer, candidates, labels, group):
    picked = parse_answer(answer)
    if picked is None:
        if not labels and re.search(r"\bno (?:suitable|matching|verified) (?:candidate|match|model)", answer, re.I):
            return "declined"
        return "invalid_id"
    if picked not in candidates:
        return "invalid_id"
    if not labels:
        return "forced_pick"
    if picked in labels:
        return "match"
    return "unlabeled" if group == "natural" else "miss"


def compare_decisions(case_ids, baseline, challenger):
    wins = losses = 0
    for case_id in case_ids:
        delta = (challenger[case_id] == "match") - (baseline[case_id] == "match")
        wins += delta == 1
        losses += delta == -1
    return {"wins": wins, "losses": losses, "ties": len(case_ids) - wins - losses}


def prepare_setting(path, method, cases, docs):
    rankings = json.loads(path.read_text(encoding="utf-8"))["holdout_rankings"]
    rag = RAGBase(index=None, llm_client=None)
    results = {}
    for case in cases:
        case_id = case["id"]
        candidates = rankings[case_id][method][:5]
        prompt = rag.build_prompt(case["query"], [docs[model_id] for model_id in candidates])
        results[case_id] = {
            "candidates": candidates,
            "request": {
                "model": EVAL_MODEL,
                "input": [
                    {"role": "developer", "content": rag.instructions},
                    {"role": "user", "content": prompt},
                ],
                "max_output_tokens": 320,
                "store": False,
            },
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--setting", metavar=("NAME", "RANKINGS_JSON", "METHOD"), nargs=3, action="append", required=True,
    )
    parser.add_argument("--documents", type=Path, default=Path("data/models.jsonl"))
    parser.add_argument("--response-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-api", action="store_true")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()
    names = [name for name, _, _ in args.setting]
    if len(names) > 3 or len(set(names)) != len(names):
        parser.error("Provide up to three uniquely named settings, with the baseline first.")

    with args.documents.open(encoding="utf-8") as source:
        documents = [json.loads(line) for line in source]
    docs = {doc["id"]: doc for doc in documents}
    cases = load_cases(HOLDOUT_PATH)
    labels = verify_labels(cases, documents)
    settings = {name: prepare_setting(Path(path), method, cases, docs) for name, path, method in args.setting}
    requests = [row["request"] for setting in settings.values() for row in setting.values()]

    call = None
    if args.allow_api:
        load_dotenv(args.env_file)
        client = OpenAI(timeout=30.0, max_retries=1)

        def call(request):
            return api_call(client, request)

    try:
        cache = collect_responses(requests, args.response_cache, call)
    except APIError as error:
        parser.exit(1, f"OpenAI request failed: {type(error).__name__}, status {getattr(error, 'status_code', None)}\n")
    report = {"requests": response_performance(list(cache.values())), "settings": {}}
    decisions = {}
    for name, setting in settings.items():
        result = []
        for case in cases:
            case_id = case["id"]
            row = setting[case_id]
            answer = cache[request_key(row["request"])]["text"]
            decision = check_answer(answer, row["candidates"], labels[case_id], case["slice"])
            result.append({
                "id": case_id, "slice": case["slice"], "query": case["query"], "candidates": row["candidates"],
                "labels": labels[case_id], "answer": answer, "picked": parse_answer(answer), "decision": decision,
            })
        counts = {group: Counter(row["decision"] for row in result if row["slice"] == group)
                  for group in ("named", "natural", "constraints", "absent")}
        report["settings"][name] = {"counts": counts, "answers": result}
        decisions[name] = {row["id"]: row["decision"] for row in result}
    baseline = decisions[names[0]]
    answerable = [case_id for case_id, ids in labels.items() if ids]
    report["vs_baseline"] = {name: compare_decisions(answerable, baseline, decisions[name]) for name in names[1:]}

    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"requests": report["requests"], "vs_baseline": report["vs_baseline"],
                      "counts": {name: rows["counts"] for name, rows in report["settings"].items()}}))


if __name__ == "__main__":
    main()
