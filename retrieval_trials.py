"""Compare pinned embedding models and input windows on the HF snapshot."""

import argparse
import json
import resource
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from minsearch import VectorSearch

from embedder import Embedder
from embedding_cache import load_or_build
from ingest import build_embed_text
from retrieval_eval import build_keyword_index, evaluate_retrieval, load_queries
from retrieval_holdout import HOLDOUT_PATH, load_cases, score_holdout, verify_labels

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True)
class Trial:
    repo: str
    revision: str
    dimensions: int
    max_tokens: int
    pooling: str = "mean"
    query_prefix: str = ""
    text: str = "short"


MINILM = Trial("Xenova/all-MiniLM-L6-v2", "751bff37182d3f1213fa05d7196b954e230abad9", 384, 128)
BGE_SMALL = Trial(
    "BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", 384, 512, "cls", BGE_QUERY_PREFIX,
)
BGE_BASE = Trial(
    "BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a", 768, 512, "cls", BGE_QUERY_PREFIX,
)
TRIALS = {
    "minilm": MINILM,
    "minilm-256-card": replace(MINILM, max_tokens=256, text="card"),
    "bge-small-short": BGE_SMALL,
    "bge-small-card": replace(BGE_SMALL, text="card"),
    "bge-base-short": BGE_BASE,
    "bge-base-card": replace(BGE_BASE, text="card"),
}


def trial_cache_key(trial):
    return json.dumps(asdict(trial), sort_keys=True)


def trial_text(doc, text):
    if text == "card":
        return f'{build_embed_text(doc, "").strip()} {doc["card_text"]}'
    return doc["embed_text"]


def peak_rss_bytes():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def run_trial(name, trial, args, documents):
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.cache_dir / f"{name}.npy"
    started = time.perf_counter()
    embed = Embedder(
        args.models / trial.repo, max_tokens=trial.max_tokens, pooling=trial.pooling, threads=args.threads,
    )
    load_seconds = time.perf_counter() - started

    started = time.perf_counter()
    # Use the same configuration fingerprint for every trial, including MiniLM.
    vectors = load_or_build(
        [trial_text(doc, trial.text) for doc in documents],
        embed, str(cache_path), batch_size=args.batch_size, identity=trial_cache_key(trial),
    )
    index_seconds = time.perf_counter() - started
    if vectors.shape != (len(documents), trial.dimensions):
        raise ValueError(f"{name}: unexpected embedding shape {vectors.shape}")

    dense = VectorSearch().fit(vectors, documents)
    lexical = build_keyword_index(documents)
    query_seconds = []

    def search_vector(query, depth):
        started = time.perf_counter()
        hits = dense.search(embed.encode(trial.query_prefix + query), num_results=depth)
        query_seconds.append(time.perf_counter() - started)
        return [hit["id"] for hit in hits]

    def search_keyword(query, depth):
        return [hit["id"] for hit in lexical.search(query, num_results=depth)]

    tasks = {doc["id"]: doc["pipeline_tag"] for doc in documents}
    queries = load_queries(args.ground_truth, tasks)
    search_vector(queries[0]["question"], 10)
    query_seconds.clear()
    report = evaluate_retrieval(queries, tasks, search_keyword, search_vector)
    report["trial"] = asdict(trial)
    report["performance"] = {
        "onnx_load_seconds": load_seconds,
        "embedding_cache_seconds": index_seconds,
        "embedding_matrix_bytes": vectors.nbytes,
        "onnx_bytes": (args.models / trial.repo / "model.onnx").stat().st_size,
        "vector_query_p50_ms": float(np.percentile(query_seconds, 50)) * 1000,
        "vector_query_p95_ms": float(np.percentile(query_seconds, 95)) * 1000,
        "process_peak_rss_bytes": peak_rss_bytes(),
        "onnx_threads": args.threads,
        "embedding_batch_size": args.batch_size,
    }
    if args.holdout:
        cases = load_cases(HOLDOUT_PATH)
        labels = verify_labels(cases, documents)
        report["holdout_vector"] = score_holdout(
            cases, labels, {case["id"]: search_vector(case["query"], 5) for case in cases},
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=TRIALS)
    parser.add_argument("--documents", type=Path, default=Path("data/models.jsonl"))
    parser.add_argument("--ground-truth", type=Path, default=Path("data/ground_truth.csv"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/trial-cache"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--holdout", action="store_true", help="Score vector retrieval on the frozen holdout.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true", help="Download the pinned model before measurement.")
    args = parser.parse_args()
    trial = TRIALS[args.trial]

    if args.fetch:
        from download import download

        download(trial.repo, trial.revision, dest=args.models)
    with args.documents.open(encoding="utf-8") as source:
        documents = [json.loads(line) for line in source]
    report = run_trial(args.trial, trial, args, documents)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.trial, json.dumps({"vector": report["metrics"]["vector"], **report["performance"]}))


if __name__ == "__main__":
    main()
