# HF Model Finder

Describe the ML task you want to solve in plain English and get matched to a pretrained model on the Hugging Face Hub. An LLM explains why the model fits and gives its exact id, ready for `from_pretrained(...)`, or says so when nothing in the index fits.

**What's in it:**

- **A resumable, 5-stage ingestion pipeline for the Hub.** It narrows 10,000 models to 3,613, with a drop count for every filter ([details](#ingestion-ingestpy)).
- **An embedding design built for a 128-token embedder.** Each model gets a dedicated `embed_text` that beats the raw card ([why](#why-a-separate-embed_text)). Longer inputs and BGE encoders were tested too ([follow-up](docs/retrieval-results.md#embedding-width-and-input-text)).
- **Evaluation end to end, not just retrieval.** Search methods, embeddings, query rewriting and prompts are compared on 300 generated queries and an agent-labelled holdout ([results](#evaluation)).
- **Guardrails and operations:** hard metadata filters, an answer that can say "no match", a monitoring dashboard, Docker Compose, a Minikube deployment, and tests with CI.

Built on material from [LLM Zoomcamp](https://github.com/DataTalksClub/llm-zoomcamp): the [minsearch](https://github.com/alexeygrigorev/minsearch) search library, the `evaluation_utils.py` helpers, and the basic RAG flow (search → prompt → LLM). Everything else here is original work. The project started as the course capstone ([certificate](https://certificate.datatalks.club/llm-zoomcamp/2026/c801ec8726a46df0b42db6cdc36764e07ece803d.pdf)), on a different subject (finding anime from a half-remembered plot), and was then repositioned to model search. The data source, prompts and every evaluation result were redone for it.

## The problem

The Hugging Face Hub hosts over a million models. Its search matches on model names and filters, so it helps when you already know what you're looking for ("whisper", "bert-base-german"). It doesn't help with "transcribe German phone calls on a CPU-only server" or "spot drug and chemical names in biomedical papers". General-purpose chatbots will answer those questions, but often from stale knowledge and sometimes with model ids that don't exist.

This app runs hybrid (keyword + vector) search over ~3,600 curated model cards, applies any hard filters (task, license, language, size), then has an LLM pick the best candidate using only what the retrieved cards say. The answer is either an exact model id from the snapshot, checked against the candidates, or an explicit "no verified match".

## How it works

```
HF Hub API  ->  ingest.py (5 stages)  ->  data/models.jsonl  (3,613 models, cleaned + filtered)
                                                 |
                                                 v
                                        embedder.py (ONNX, local, free)
                                                 |
                                                 v
                          search_backends.CatalogSearch  (minsearch keyword + vector,
                                                 |        vector-first RRF, filters)
                             query  ------------>|-------- retrieve top-5 candidates
                                                 |
                                                 v
                          model_finder.ModelFinder  (LLM picks one model or "no match";
                                                 |        id checked against candidates)
                                                 |
                                                 v
                                        Streamlit app (app.py)
                                                 |
                                                 v
                             SQLite (conversations + feedback)  ->  dashboard.py
```

### Ingestion (`ingest.py`)

Model metadata and model cards arrive through different API calls, so ingestion runs in five stages. Each stage writes its output to disk, so a crash or rate limit costs nothing on rerun.

1. **Sweep.** One `HfApi().list_models()` call fetches metadata for the 10,000 most-downloaded public models: task, library, tags, license, languages, downloads and parameter count. It takes about 10 seconds. Gated repos (e.g. Llama) are excluded server-side with `gated=False`, because a recommendation you can't download without approval is not useful.
2. **Metadata filters.** These drop:

   | Reason | Dropped | Why |
   |---|---|---|
   | no task (`pipeline_tag`) | 1,985 | can't say what the model is for |
   | quantized / format variants | 2,368 | GGUF/AWQ/GPTQ/MLX/FP8 copies of other models, detected from the repo id, library and tags |
   | per-author cap (25) | 1,477 | one org alone had 507 near-identical NER models in the top 10k |
   | test / dummy repos | 210 | `tiny-random-*`, `*-test`, internal testing orgs |
   | re-upload orgs | 130 | accounts that mirror other people's models |

   Quantized copies aren't detected from the Hub's own `baseModels.relation` field, because it's unreliable: it labels `sentence-transformers/all-MiniLM-L6-v2` as "quantized".
3. **Card fetch.** For each of the 3,830 remaining models, the README is fetched with `ModelCard.load()` on 8 threads, at about 13 cards/s without a token. Each card is appended to `data/raw_cards.jsonl` as it arrives, and a rerun skips ids already saved. Repos with no README (404) are recorded and never retried; network errors are retried on the next run.
4. **Clean.** The Markdown/HTML is stripped of comments, code blocks, badges, images, tables and URLs, and links are unwrapped. Cards are dropped if they have no README (58), are mostly `[More Information Needed]` placeholders (48), or contain no usable prose at all (111).
5. **Build.** Tags are split into structured fields: license, languages, datasets, base models, and the remaining topic tags. Two texts are built per model:
   - `card_text`: the cleaned card capped at 2,000 characters, shown to the LLM and in the UI.
   - `embed_text`: what the embedder actually sees, explained below.

Kept: **3,613 of 10,000**, across 54 tasks. The largest are text generation (912), vision-language (279), sentence embeddings (248), text classification (227), speech recognition (218) and masked-language encoders (204). Per-run stats are written to `data/ingest_stats.json`.

### Why a separate `embed_text`

The embedding model (`all-MiniLM-L6-v2`) truncates input at **128 tokens**, about 70 words of a typical model card. Those first 70 words are usually a title, badges and links, so embedding the raw card mostly embeds noise. `embed_text` packs the signal into that window instead: a plain-language description of the task, then library, languages, up to 8 topic tags, and the card's first real prose paragraph.

The window is a trade-off, not free. Header plus card excerpt at 256 tokens finds the exact model in 107 of 300 top-five lists vs 89 for `embed_text`, because the details that tell similar models apart sit further down the card. But on the holdout it produced fewer verified answers (19 vs 25 of 45), so `embed_text` ships. See the [follow-up](docs/retrieval-results.md#embedding-width-and-input-text).

The task description matters more than it looks. Bare tag names embed almost identically when they share words, so before this was added, "transcribe English speech to text" retrieved only text-to-speech models. Descriptions that spell out the direction ("transcribes spoken audio into written text", "reads written text aloud") fixed it. Experiment C below measures this.

### The rest of the pipeline

- **Embeddings**: [ONNX Runtime](https://onnxruntime.ai/) runs `Xenova/all-MiniLM-L6-v2` locally (`embedder.py`), with no API calls and no cost.
- **Retrieval**: [minsearch](https://github.com/alexeygrigorev/minsearch)'s in-memory keyword and vector indexes. Reciprocal rank fusion combines the rankings and favors the vector result when scores tie. Named repositories benefit from the keyword index without an extra model call.
- **Answer generation**: [`ModelFinder`](model_finder.py) checks the retrieved candidates against the request and returns a structured recommendation or a no-match result. An explicit task, license, language, or parameter limit applies before the top five are chosen. If no candidate qualifies, the app can return immediately without an LLM call.
- **Interface**: a Streamlit chat app (`app.py`). Example tasks in the sidebar run with one click. Each answer comes with the retrieved candidates (Hub link, metadata, card excerpt; the picked one is marked) and thumbs up/down feedback.
- **Monitoring**: every query, answer and response time is logged to SQLite (`db.py`). A separate Streamlit dashboard (`dashboard.py`) shows usage, response times, feedback and the most recommended models.

## Dataset & scope

The corpus is a **curated snapshot of popular models**, not the whole Hub:

- **Popularity bias.** It includes only models from the top 10,000 by downloads. The least-downloaded kept model had ~6,200 downloads in the last 30 days. The app is good at finding well-established options and won't know brand-new or niche models. If a very specific query gets a weak match, the model most likely isn't in the corpus, rather than retrieval having failed.
- **30-day window.** The Hub sorts by rolling 30-day downloads; sorting by all-time downloads is rejected by the API. So *which* models make the cut depends on when `ingest.py` runs, and re-running it later gives a somewhat different corpus. All-time downloads are stored and shown alongside the 30-day count. The exact corpus used for every number in this README is published as the Hugging Face dataset [`ilovecmajor/hf-model-finder-snapshot`](https://huggingface.co/datasets/ilovecmajor/hf-model-finder-snapshot).
- **Deliberate exclusions.** Gated models, quantized copies and more than 25 models per author are left out. The app recommends an original model; you choose your own quantization.

## Evaluation

Two rounds. **September 2026**: experiments A–E below built the first pipeline (vector search, single-pick prompt). **December 2026**: a [follow-up](docs/retrieval-results.md) added a holdout generated and labelled by a coding agent and changed what ships. The December results first:

- **Search: vector-first hybrid now ships.** On 45 labelled holdout queries, with the September answer prompt, it gave 32 card-verified answers vs 25 for vector search. That is 9 wins and 2 losses on the same queries: suggestive, not conclusive (sign test p ≈ 0.07). Its clear win is named-repository queries: 15 of 15 in the top five vs 8.
- **Answer: a stricter structured prompt** (`model_finder.py`) can return "no match". Checked separately on the holdout: it declined all 15 requests for models not in the corpus, satisfied 15 of 15 hard-constraint and 15 of 15 named queries, and matched the labels on 6 of 15 natural-language ones (of the other 9: 3 verified alternatives, 2 unverified picks, 4 declines).
- **Embeddings: the short `embed_text` stays.** Longer card input and BGE encoders find more exact models (MiniLM card 107, BGE-base card 118 vs 89 of 300). Only longer MiniLM input was answer-tested, and it gave fewer verified answers (19 vs 25), so it isn't shipped. BGE was compared on retrieval only.

To rerun the December retrieval comparison without an API key:

```sh
uv run python download.py
uv run python ingest.py --from-snapshot
uv run python -m retrieval_eval --output data/retrieval_results.json
```

It reproduces the September retrieval numbers below and adds vector-first hybrid: 105 exact hits and 226 right-task-first out of 300, vs 89 and 229 for vector.

### September experiments

All numbers in this section come from `evaluation.ipynb`, run on the 2026-09-24 corpus published as [`ilovecmajor/hf-model-finder-snapshot`](https://huggingface.co/datasets/ilovecmajor/hf-model-finder-snapshot). They were produced fresh for this dataset: results from the anime version of this project were not carried over. To reproduce them, download that corpus with `uv run python ingest.py --from-snapshot` instead of running a fresh ingest. The retrieval numbers then come out exactly the same; the judge and rewrite numbers call an LLM, so they vary slightly between runs.

**How big a difference counts.** With 300 queries, a hit rate near 0.3 has a standard error of about 0.026, so gaps under ~0.05 (about 15 queries) are treated as noise. For the judge, with 50 answers, the band is about ±0.13 (about 7 answers). This is a rough two-standard-error rule; comparisons on the same queries are somewhat tighter, so it errs on the side of caution. Every verdict below uses it.

#### Ground truth (Experiment A)

For 100 randomly sampled models, an LLM wrote 3 search queries each that someone who needs *that* model might type, giving 300 (query, model) pairs. Generation cost $0.08.

- **No name leakage.** Queries may not mention the model id, org, model family or architecture names (Qwen, BERT, Whisper, CLIP...) or dataset names. Otherwise retrieval becomes a trivial name lookup.
- **Several right answers.** Unlike looking up one specific item, "English sentiment classifier" has many valid models. Queries combine the task with the model's distinguishing traits (domain, language, size) to keep the exact-id metric meaningful. Two task-level metrics are reported alongside it: whether a model of the right task appears in the top 5 (**task hit**), and whether the top result has the right task (**task@1**).

#### Retrieval: three methods compared (Experiment B)

| Method | Hit rate | MRR | Task hit | Task@1 |
|---|---|---|---|---|
| Keyword | 0.270 | 0.178 | 0.663 | 0.490 |
| **Vector (September pick)** | 0.297 | 0.195 | **0.897** | **0.763** |
| Hybrid (RRF) | **0.337** | **0.221** | 0.863 | 0.583 |

- **Beyond noise: vector puts a model of the right task first far more often** than hybrid (task@1 0.763 vs 0.583, 54 queries). Keyword matches drag wrong-task models into the top ranks. Keyword alone is also clearly worse at getting the right task into the top 5.
- **Within noise: exact-model hit rate.** Hybrid is ahead of vector by 12 queries, and keyword is only 8 behind vector, since model queries share exact vocabulary with model cards ("NER", "Bengali", "toxic"). Sweeping RRF's `k` from 1 to 60 barely changes hybrid's number, so it's not a tuning artifact, but the gap is suggestive, not conclusive.

Vector vs hybrid was then compared end to end in Experiment D.

#### What to embed (Experiment C)

| Text embedded per model | Hit rate | MRR | Task hit | Task@1 |
|---|---|---|---|---|
| Raw card | 0.287 | 0.184 | 0.887 | 0.683 |
| **`embed_text` (shipped)** | 0.297 | 0.195 | **0.897** | 0.763 |
| `embed_text`, bare task tag | 0.270 | 0.171 | 0.883 | 0.740 |
| Metadata only (no prose) | 0.180 | 0.115 | 0.770 | 0.647 |
| Name words + `embed_text` | **0.310** | **0.208** | 0.883 | **0.770** |

- **Beyond noise: raw cards rank the right task first much less often** (task@1 0.683 vs 0.763, 24 queries). Even after cleaning, their first 128 tokens are mostly titles, link labels and release notes rather than what the model does.
- **Beyond noise: card prose carries most of the signal.** Metadata alone is clearly worst.
- **Within noise, but consistent: task descriptions vs bare tag names.** They're ahead on every metric, though no single gap clears the band. They ship because they fix a concrete failure: with bare tags, "transcribe English speech to text" retrieved only text-to-speech models.
- **Within noise: the repo name's words** (+4 queries, with a slightly lower task hit rate), so they aren't shipped.

#### LLM output: prompts and retrieval, judged end to end (Experiment D)

An offline LLM judge (`judge.py`) checks whether the final answer recommends the ground-truth model, **or a different model that satisfies every constraint in the query at least as well**. The same 50 sampled queries were used for each configuration:

| Configuration | Good (n=50) | Cost for 50 answers |
|---|---|---|
| Open-ended prompt (may list several) + vector | 62% | $0.162 |
| **Forced single pick + vector (September pick)** | **68%** | $0.117 |
| Forced single pick + hybrid | **68%** | $0.112 |

- **Vector vs hybrid: a tie** at 34/50, so the September version shipped the simpler vector search. The [follow-up](docs/retrieval-results.md#answer-outcomes) changed this: with vector-first tie-breaking, hybrid won 9 and lost 2 on 45 holdout queries, and it ships now (see above).
- **Within noise: the forced single pick is 3 answers ahead of the open-ended prompt** (the band is ±7). It ships on practical grounds: ~27% cheaper, and its parseable `ANSWER:` line feeds the dashboard's "most recommended model" chart.
- **Exact-id hit rate understates quality.** At least 4 of that configuration's 34 "good" verdicts were equally valid alternatives to the ground-truth model, such as another English financial-sentiment classifier.

#### Query rewriting: evaluated, not shipped (Experiment E)

`query_rewrite.py` has an LLM rewrite the user's query into model-card vocabulary before retrieval: a short phrase, not a paragraph. For example, "lightweight entity extraction model for many languages" becomes "multilingual token classification / named entity recognition lightweight model".

| Method | Hit rate | MRR | Task hit | Task@1 |
|---|---|---|---|---|
| **Vector (September pick)** | **0.297** | **0.195** | **0.897** | 0.763 |
| Vector + rewrite | 0.270 | 0.175 | 0.867 | **0.770** |
| Hybrid | 0.337 | 0.221 | 0.863 | 0.583 |
| Hybrid + rewrite | 0.300 | 0.204 | 0.857 | 0.677 |

**No gain for the September setup, and an extra LLM call per query.** For vector search every gap is within noise, so rewriting has no measurable effect there. It does lift hybrid's task@1 beyond noise (0.583 → 0.677, 28 queries), because the rewritten phrase uses the cards' task vocabulary. But hybrid + rewrite still ranks the right task first less often than plain vector (0.763), which needs no LLM call. Since rewriting adds an LLM round trip, and its latency, before retrieval starts, it isn't shipped. An earlier run, before `embed_text` carried task descriptions, showed rewriting ahead on task@1 (+11 queries). That was also within noise, so it's at most a hint that index-side task descriptions and query rewriting overlap.

## Running it

### Locally

```bash
uv sync
cp .env.example .env         # add your OPENAI_API_KEY
uv run python download.py    # one-time: fetches the ONNX embedding model (~90MB)
uv run python ingest.py      # one-time: pulls + filters a fresh Hub snapshot (~5-10 min)
                             #   or: ingest.py --from-snapshot  (the published corpus, seconds)
make run                     # the app, http://localhost:8501
make dashboard               # the dashboard, http://localhost:8502 (separate terminal)
```

`ingest.py` resumes where it stopped if interrupted. It reuses the saved metadata sweep; pass `--refresh` to pull a fresh one. The first app launch embeds all 3,613 models (~40s) and caches the result to `data/model_embeddings.npy`. Later launches load the cache, which is rebuilt automatically whenever any model's `embed_text` changes.

Only the offline steps (`ingest.py`, `download.py`, `scripts/pull_sample.py`) use `huggingface-hub` directly, so it's declared in an `ingest` dependency group (installed by `uv sync` by default) rather than as a runtime dependency. The running app never calls the Hub.

### With Docker

```bash
cp .env.example .env        # add your OPENAI_API_KEY
uv run python download.py && uv run python ingest.py   # or ingest.py --from-snapshot; generate data/ and models/ first, see below
make docker-up               # app: localhost:8501, dashboard: localhost:8502
make docker-down
```

The Docker image bakes in `data/` and `models/` at build time, so containers start fast and never call the Hub at runtime. Run the ingestion and download steps locally once, before `docker compose build` picks them up. The raw ingest dumps are excluded from the build context. The app and dashboard run as separate containers sharing a Docker volume for the SQLite monitoring database, so feedback given in the app immediately shows up in the dashboard. Both containers run as an unprivileged `app` user from a single image build. A volume created by an older, root-running build of this project needs a one-time ownership fix: `docker compose run --rm --no-deps --user root app chown -R app:app /app/state`.

### With Kubernetes

The same app runs on Minikube from 8 plain manifests in [`k8s/`](k8s/), with no Helm or Kustomize so each primitive stays visible:
- Namespace and ConfigMap
- Secret (created imperatively from `.env`, never committed)
- PVC
- two Deployments + Services (app + dashboard, sharing one PVC-backed SQLite file so feedback syncs between them)
- an optional Ingress for host-based routing (`make k8s-ingress`, not part of the default apply)

It was built as a Kubernetes learning exercise on top of this project.

Prerequisites are the same as "With Docker" above: a populated `.env` and `data/`/`models/` generated locally, so `k8s-build` has something to bake into the image.

```bash
minikube start --driver=docker --cpus=4 --memory=6g
make k8s-build && make k8s-apply
make k8s-status         # verify: both Deployments 1/1, PVC Bound
make k8s-open-app       # opens the app — minikube service, no sudo/hosts-file needed
make k8s-open-dashboard # opens the dashboard the same way
```

Full design writeup (shared-SQLite tradeoff, secrets handling, optional Ingress path) in [`k8s/README.md`](k8s/README.md).

## Project structure

```
ingest.py              - 5-stage HF Hub ingestion: sweep, filter, fetch cards, clean, build
scripts/pull_sample.py  - quick HF Hub pilot pull used to explore the data before ingest.py
download.py              - fetches the ONNX embedding model
embedder.py               - ONNX embedding wrapper (encode/encode_batch)
rag_helper.py              - RAGBase, the September answer flow (used by the evaluation)
search_backends.py          - keyword + vector indexes, vector-first RRF fusion, metadata filters
model_finder.py              - structured recommendation or no-match over the filtered candidates
query_rewrite.py              - LLM query rewriting + RewritingVectorIndexAdapter
                                 (evaluated, not shipped)
evaluation_utils.py             - structured-output + parallel-eval helpers (from the course)
judge.py                          - offline LLM-as-judge for end-to-end answer quality
evaluation.ipynb                   - experiments A-E: ground truth, retrieval, embed text,
                                      prompt/retrieval judging, query rewriting
retrieval_*.py, evaluate_answers.py - follow-up: offline retrieval eval, encoder trials, rewrites,
                                      labelled holdout, answer replay (docs/retrieval-results.md)
app.py                              - the Streamlit app
auth.py                             - optional password gate for the app
dashboard.py                         - the monitoring dashboard
db.py                                 - SQLite: conversations + feedback
k8s/                                   - Minikube manifests + design notes
```

## Feature map

| Area | Where |
|---|---|
| Problem it solves | This README, "The problem" |
| Retrieval + generation flow | "How it works": knowledge base + LLM |
| Ingestion pipeline | `ingest.py`; "Ingestion" above, with drop counts per filter |
| Retrieval evaluation | "Evaluation": Experiments B and C, then the follow-up's holdout decided the shipped configuration |
| LLM output evaluation | "Evaluation": Experiment D, prompt variants judged end to end |
| Interface | Streamlit app (`app.py`) |
| Monitoring | `db.py` + `dashboard.py`: user feedback collected, dashboard with 5 charts |
| Containerization | `docker-compose.yml`: app + dashboard |
| Reproducibility | `uv.lock` pins dependencies; the evaluated corpus is published as [`ilovecmajor/hf-model-finder-snapshot`](https://huggingface.co/datasets/ilovecmajor/hf-model-finder-snapshot) (`ingest.py --from-snapshot`, pinned to one revision) together with the committed `data/ground_truth.csv`, so the retrieval numbers reproduce exactly; `ingest.py` builds a fresh corpus |
| Hybrid search | Published Experiments B and D and the follow-up evaluation of vector-first fusion |
| Query rewriting | Experiment E: evaluated, not shipped (no gain over plain vector, extra LLM call) |
| Kubernetes deployment | "With Kubernetes": `k8s/` manifests; `make k8s-apply`, then `make k8s-status` and `make k8s-open-app` to verify |

## Data source & attribution

Model metadata and model cards come from the [Hugging Face Hub](https://huggingface.co/) through its public API (`huggingface_hub`). Model cards are written by each model's authors and remain theirs. The app shows short cleaned excerpts and always links to the original model page. Check each model's own license (shown in the app) before using it. Used for non-commercial, educational purposes.
