"""Evaluate offline rankings with cached OpenAI query rewrites."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from minsearch import VectorSearch
from openai import APIError, OpenAI

from embedder import Embedder
from embedding_cache import load_or_build
from query_rewrite import REWRITE_INSTRUCTIONS
from retrieval_eval import FUSION_DEPTH, RESULT_DEPTH, build_keyword_index, fuse_rankings, load_queries, score_rankings
from retrieval_holdout import HOLDOUT_PATH, load_cases, score_holdout, verify_labels
from retrieval_trials import TRIALS, trial_cache_key, trial_text

EVAL_MODEL = "gpt-5.4-mini-2026-03-17"


def request_key(request):
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


def collect_responses(requests, path, call, *, workers=4):
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    needed = {request_key(request): request for request in requests}
    pending = {key: request for key, request in needed.items() if key not in cache}

    def checkpoint(key, response):
        cache[key] = response
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(cache, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(path)

    if pending and call is not None:
        # Verify credentials, model and connectivity before issuing concurrent paid requests.
        first = next(iter(pending))
        checkpoint(first, call(pending.pop(first)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for key, response in zip(pending, pool.map(call, pending.values()), strict=True):
                checkpoint(key, response)
    if needed.keys() - cache.keys():
        raise ValueError("Requested responses are missing. Populate the cache with --allow-api.")
    return {key: cache[key] for key in needed}


def api_call(client, request):
    started = time.perf_counter()
    response = client.responses.create(**request)
    return {
        "text": response.output_text.strip(),
        "model": response.model,
        "seconds": time.perf_counter() - started,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "cached_input_tokens": response.usage.input_tokens_details.cached_tokens,
    }


def rewrite_request(question):
    return {
        "model": EVAL_MODEL,
        "input": [
            {"role": "developer", "content": REWRITE_INSTRUCTIONS},
            {"role": "user", "content": question},
        ],
        "max_output_tokens": 96,
        "store": False,
    }


def compare_query(raw, rewrite, dense_search, keyword_search):
    rewrite = rewrite.strip()
    raw_dense = dense_search(raw, FUSION_DEPTH)
    raw_keyword = keyword_search(raw, FUSION_DEPTH)
    if rewrite and rewrite.casefold() != raw.strip().casefold():
        rewritten_dense = dense_search(rewrite, FUSION_DEPTH)
        rewritten_keyword = keyword_search(rewrite, FUSION_DEPTH)
        combined_dense = dense_search(f"{raw}\n{rewrite}", FUSION_DEPTH)
    else:
        rewritten_dense = combined_dense = raw_dense
        rewritten_keyword = raw_keyword

    return {
        "vector": raw_dense[:RESULT_DEPTH],
        "hybrid_keyword_first": fuse_rankings(raw_keyword, raw_dense, tie_break="keyword"),
        "hybrid_vector_first": fuse_rankings(raw_keyword, raw_dense, tie_break="vector"),
        "vector_rewrite": rewritten_dense[:RESULT_DEPTH],
        "hybrid_keyword_first_rewrite": fuse_rankings(rewritten_keyword, rewritten_dense, tie_break="keyword"),
        "hybrid_vector_first_rewrite": fuse_rankings(rewritten_keyword, rewritten_dense, tie_break="vector"),
        "vector_combined": combined_dense[:RESULT_DEPTH],
        "hybrid_vector_first_combined": fuse_rankings(raw_keyword, combined_dense, tie_break="vector"),
    }


def response_performance(responses):
    input_tokens = sum(entry["input_tokens"] for entry in responses)
    output_tokens = sum(entry["output_tokens"] for entry in responses)
    cached = sum(entry["cached_input_tokens"] for entry in responses)
    return {
        "requests": len(responses),
        "seconds_p50": float(np.percentile([entry["seconds"] for entry in responses], 50)),
        "seconds_p95": float(np.percentile([entry["seconds"] for entry in responses], 95)),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_usd": ((input_tokens - cached) * 0.75 + cached * 0.075 + output_tokens * 4.5) / 1_000_000,
    }


def retrieval_functions(args, documents):
    trial = TRIALS[args.trial]
    embed = Embedder(args.models / trial.repo, max_tokens=trial.max_tokens, pooling=trial.pooling, threads=4)
    cache = args.cache_dir / f"{args.trial}.npy"
    vectors = load_or_build(
        [trial_text(doc, trial.text) for doc in documents], embed, str(cache), identity=trial_cache_key(trial),
    )
    dense = VectorSearch().fit(vectors, documents)
    lexical = build_keyword_index(documents)

    def search_dense(query, depth):
        return [doc["id"] for doc in dense.search(embed.encode(trial.query_prefix + query), num_results=depth)]

    def search_keyword(query, depth):
        return [doc["id"] for doc in lexical.search(query, num_results=depth)]

    return search_dense, search_keyword


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", choices=TRIALS, help="Omit to populate the rewrite cache only.")
    parser.add_argument("--documents", type=Path, default=Path("data/models.jsonl"))
    parser.add_argument("--ground-truth", type=Path, default=Path("data/ground_truth.csv"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/trial-cache"))
    parser.add_argument("--response-cache", type=Path, required=True)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--allow-api", action="store_true")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.trial and not args.output:
        parser.error("--trial requires --output")

    with args.documents.open(encoding="utf-8") as source:
        documents = [json.loads(line) for line in source]
    tasks = {doc["id"]: doc["pipeline_tag"] for doc in documents}
    queries = load_queries(args.ground_truth, tasks)
    holdout = load_cases(HOLDOUT_PATH) if args.holdout else []
    texts = [row["question"] for row in queries] + [row["query"] for row in holdout]
    requests = {query: rewrite_request(query) for query in texts}
    call = None
    if args.allow_api:
        load_dotenv(args.env_file)
        client = OpenAI(timeout=20.0, max_retries=1)

        def call(request):
            return api_call(client, request)

    try:
        cache = collect_responses(requests.values(), args.response_cache, call)
    except APIError as error:
        parser.exit(1, f"OpenAI request failed: {type(error).__name__}, status {getattr(error, 'status_code', None)}\n")
    responses = {query: cache[request_key(request)] for query, request in requests.items()}
    perf = response_performance(list(responses.values()))
    print(json.dumps(perf), flush=True)
    if not args.trial:
        return

    search_dense, search_keyword = retrieval_functions(args, documents)
    ranked = {
        query: compare_query(query, response["text"], search_dense, search_keyword)
        for query, response in responses.items()
    }
    ranked_queries = [{**q, "rankings": ranked[q["question"]]} for q in queries]
    methods = ranked_queries[0]["rankings"]
    report = {
        "trial": args.trial,
        "metrics": {method: score_rankings(ranked_queries, tasks, method) for method in methods},
        "rewrite_requests": perf,
        "queries": ranked_queries,
    }
    if holdout:
        labels = verify_labels(holdout, documents)
        report["holdout"] = {
            method: score_holdout(holdout, labels, {case["id"]: ranked[case["query"]][method] for case in holdout})
            for method in methods
        }
        report["holdout_rankings"] = {case["id"]: ranked[case["query"]] for case in holdout}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"]))


if __name__ == "__main__":
    main()
