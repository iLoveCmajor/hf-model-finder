# HF Model Finder retrieval follow-up

December 2026 follow-up to the September experiments in the README, run on the same
pinned 3,613-model snapshot. It adds a holdout generated and labelled by a coding agent (`data/retrieval_holdout.jsonl`:
15 natural-language, 15 named-repository, 15 hard-constraint and 15 absent-model queries)
and compares encoders, fusion, rewrites and answer prompts.

The app keeps the compact MiniLM encoder and uses vector-first reciprocal
rank fusion. On the frozen 45 answerable queries, the original answer prompt
produced 32 card-verified recommendations with this hybrid search, compared
with 25 for vector-only search. The largest gain came from queries that asked
for a specific repository. The app still makes a single answer call and uses
a structured no-match result when it cannot verify a recommendation.

## Embedding width and input text

The experiment used the pinned 3,613-model snapshot, 300 original queries, CPU
ONNX with four threads, and batches of 16 for corpus embeddings. Both BGE sizes
used the same 512-token window, CLS pooling, query prefix, and input variants.
Short input was the original `embed_text`. Card input kept the task and
metadata header and appended the stored cleaned card excerpt.

| Encoder and input | Dimensions | Window | Exact hit@5 | MRR@5 | Right task @1 | ONNX MiB | Matrix MiB | Cold peak RSS MiB | Query p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniLM, short | 384 | 128 | 89 | 0.193 | 229 | 86 | 10.6 | 417 | 20.8 |
| MiniLM, card | 384 | 256 | 107 | 0.215 | 238 | 86 | 10.6 | 559 | 8.8 |
| BGE-small, short | 384 | 512 | 70 | 0.144 | 202 | 127 | 5.3 | 855 | 9.4 |
| BGE-small, card | 384 | 512 | 101 | 0.226 | 221 | 127 | 5.3 | 1,095 | 9.8 |
| BGE-base, short | 768 | 512 | 90 | 0.183 | 204 | 416 | 10.6 | 960 | 29.5 |
| BGE-base, card | 768 | 512 | 118 | 0.240 | 224 | 416 | 10.6 | 1,244 | 55.7 |

With the same short input, BGE-base gained 34 exact hits and lost 14 versus
BGE-small. The paired gain was 6.7 percentage points with a target-grouped
95% interval of +2.0 to +11.7 points. BGE-base found one more exact model than
MiniLM overall and had 25 fewer right-task first picks. BGE-base also changes
the size of the encoder, so this comparison measures the two BGE models at
their respective output widths.

With the card input, BGE-base reached 118 exact hits, versus 101 for BGE-small.
Its paired gain was +5.7 percentage points with a 95% interval of −0.3 to
+11.7 points. Within BGE-base, switching from short input to card input gained
28 exact hits and 20 right-task first results. The wider ONNX checkpoint was
416 MiB and the card embedding build took 21.8 minutes. The peak above is from
building the corpus on the host. The separate Minikube measurements describe
the selected MiniLM hybrid app.

Before truncation, the short input had a median of 89 tokens and a 90th
percentile of 138 tokens. The task header plus card excerpt had a median of
463 tokens and a 90th percentile of 578. The 512-token BGE window clipped
1,060 of the 3,613 long inputs.

The trial rebuilt the original MiniLM cache in batches of 16 with four ONNX
threads. The historical evaluator reuses its earlier cache, which gives MRR
.195 with the same exact-hit and right-task-first counts. Matrix size also
depends on dtype. MiniLM's masked mean here produces float64 and BGE's
CLS pooling produces float32.

On the original queries, longer-input MiniLM gained 42 exact hits and lost
24. The paired gain was 6.0 percentage points with a target-grouped 95%
bootstrap interval of −0.3 to +13.0 points. On the new queries it produced
fewer verified recommendations than either original MiniLM setting.

## Hybrid search and rewrites

| MiniLM input and method | Original exact hit@5 (300) | Original right task @1 (300) | Held-out acceptable hit@5 (45) |
|---|---:|---:|---:|
| Short, vector baseline | 89 | 229 | 22 |
| Short, keyword-first hybrid | 101 | 175 | 28 |
| Short, vector-first hybrid | 105 | 226 | 29 |
| Short, rewrite-only vector | 86 | 238 | 29 |
| Short, raw plus rewrite, vector | 92 | 234 | 29 |
| Short, raw plus rewrite, vector-first hybrid | 105 | 229 | 33 |
| Longer card input, vector | 107 | 238 | 19 |
| Longer card input, raw plus rewrite, vector-first hybrid | 119 | 233 | 29 |
| BGE-small card, vector-first hybrid | 120 | 209 | 29 |
| BGE-small card, raw plus rewrite, vector-first hybrid | 124 | 235 | 29 |
| BGE-base short, vector-first hybrid | 100 | 214 | 27 |
| BGE-base short, raw plus rewrite, vector-first hybrid | 105 | 237 | 29 |
| BGE-base card, vector | 118 | 224 | 23 |
| BGE-base card, vector-first hybrid | 123 | 224 | 26 |
| BGE-base card, rewrite-only vector-first hybrid | 120 | 236 | 32 |
| BGE-base card, raw plus rewrite, vector-first hybrid | 134 | 237 | 30 |

Vector-first hybrid gained 28 exact hits and lost 12 against vector on the
same original queries. The paired gain was 5.3 percentage points with a
target-grouped 95% bootstrap interval of +1.0 to +10.7 points. Right-task
first moved by −1.0 point with an interval of −4.0 to +2.3 points. On the 15
named-model queries, vector-first hybrid put the exact model in the top five
15 times, versus 8 for vector.

Keeping the original query alongside a rewrite improved held-out top-five
coverage in several settings. For the selected encoder and fusion policy it
added four hits. The 360 rewrites added 0.76 s at p50 and 1.16 s at p95, with
an estimated total cost of $0.062. The best 768d rewrite variant reached 32 of 45 held-out top-five matches.
Short MiniLM reached 33 with raw plus rewrite and 29 with the raw query alone.
The app uses the raw query with short MiniLM hybrid, the configuration selected
by the paired answer comparison. Costs use the
[OpenAI GPT-5.4 mini rates](https://developers.openai.com/api/docs/models/gpt-5.4-mini).

## Answer outcomes

All three retrieval settings used the original single-pick answer prompt
with the same pinned GPT-5.4 mini snapshot. The initial score verifies a
selected ID against the frozen labels. Review of the selected models' pinned
card excerpts recognized the following additional acceptable alternatives:

- Financial sentiment (natural-02) used `Bencode92/tradepulse-finbert-sentiment`.
  Its documented financial sentiment labels cover negative, neutral and positive.
- Image captioning (natural-05) used `wraps/moondream-caption`, whose card
  documents fine-tuning for descriptive image captions.
- Passage reranking (natural-07) used `cross-encoder/ms-marco-electra-base`,
  trained to reorder passages by query relevance.
- Zero-shot forecasting (natural-10) used `NX-AI/TiRex` or
  `AutonLab/MOMENT-1-small`. Both cards document zero-shot forecasting.
- Named entities (natural-11) used `Davlan/xlm-roberta-base-ner-hrl`. The card
  lists English and person, location and organization labels.

The holdout labels remain frozen. For unlisted alternatives without supporting
evidence for the requested behavior in the snapshot excerpt, the result stays
unverified.

| Retrieval with original answer prompt | Frozen-label matches (45) | Matches after card review (45) | Named matches (15) | Absent cases that still got a pick (15) |
|---|---:|---:|---:|---:|
| Short MiniLM, vector | 22 | 25 | 8 | 15 |
| Longer-input MiniLM, vector | 16 | 19 | 6 | 15 |
| Short MiniLM, vector-first hybrid | 29 | 32 | 15 | 15 |

Compared with vector, hybrid won 9 queries and lost 2 after card review. The
180 answer calls had an estimated total cost of $0.387.

The app's structured flow was checked separately with the selected hybrid
backend and explicit metadata filters for the constraint cases. It verified
15 of 15 named cases and 15 of 15 hard-constraint cases. It declined all 15
absent cases. Eight had no eligible candidates and needed no API request.
On the natural-language slice, 6 of 15 queries returned a frozen-label match.
Each of the other nine ranked lists lacked a frozen-label match. Three selected
alternatives were supported by their card excerpts, two more remained
unverified, and four answers declined.

## Minikube validation

The local image built from `304b561` rolled out in the separate
`hf-finder-eval` profile. The health endpoint returned HTTP 200. A cold
Streamlit test session initialized in 23.2 s and reused the baked embedding
cache. With the actual snapshot and a stubbed provider, an Apache-2.0 table QA
request returned no match without calling the provider. Changing to MIT
returned the verified TAPEX model and linked its repository.

On 30 interleaved queries at the configured 500 mCPU limit, local retrieval
p50 was 595 ms for vector and 650 ms for hybrid. Observed p95 was 1,192 ms
and 998 ms, respectively. Peak cgroup memory was 410 MiB against a 1,024 MiB
limit. These are local smoke measurements.

With the isolated deployment running and a dummy API key, the same
behavioral check can be run without a browser:

```sh
kubectl --context hf-finder-eval -n hf-model-finder exec -i \
  deployment/hf-model-finder-app -- env STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
  python - < tests/minikube_smoke.py
```

## Reproduce

Use the published dataset and pinned local ONNX models. The historical
baseline and the frozen response replay need no OpenAI API key.

```sh
uv run python ingest.py --from-snapshot
uv run python download.py
uv run python -m retrieval_eval --output data/retrieval_results.json
uv run python -m retrieval_holdout

mkdir -p data/trial-results
for trial in minilm minilm-256-card bge-small-short bge-small-card bge-base-short bge-base-card; do
  uv run python -m retrieval_trials "$trial" --fetch --models trial-models \
    --output "data/trial-results/$trial.json"
done

uv run python -m retrieval_rewrites --trial minilm --models trial-models --holdout \
  --response-cache data/benchmark_rewrites.json --output data/trial-results/minilm-rewrite.json
uv run python -m retrieval_rewrites --trial bge-base-card --models trial-models --holdout \
  --response-cache data/benchmark_rewrites.json --output data/trial-results/bge-base-card-rewrite.json
uv run python -m retrieval_compare data/trial-results/minilm-rewrite.json \
  data/trial-results/minilm-rewrite.json --challenger-method hybrid_vector_first

uv run python -m evaluate_answers \
  --setting shipped data/benchmark_finalists.json shipped \
  --setting minilm-card data/benchmark_finalists.json minilm-card \
  --setting hybrid data/benchmark_finalists.json hybrid \
  --response-cache data/benchmark_answers.json --output data/trial-results/answer-replay.json
```
