# Retrieval evaluation plan

## Tasks 1 and 2

Process tier **Light**. The command runs locally on a fixed snapshot and does
not change the app. The historical benchmark is the independent acceptance
check. Existing CI runs the unit tests and lint on pushes and pull requests.

- R1. The offline command evaluates all 300 committed query rows with the
  published snapshot and pinned MiniLM. Keyword, vector and keyword-first
  hybrid must match the notebook's four metrics. A query whose target is absent
  must fail the run with a useful error.
- R2. Two explicit RRF tie-break choices preserve the score formula and
  candidate depth. On the published snapshot, keyword-first produces 101
  exact matches in the top five and 175 right-task first results. Vector-first
  produces 105 and 226, respectively.
- R3. Report aggregate metrics and optionally write each query's ranked model
  IDs. Count empty rankings as misses. The command needs no API credentials.

## Task 3 · Frozen holdout

The 60 queries are split evenly across named models, natural task descriptions,
hard metadata constraints and cases absent from the pinned snapshot. The
natural slice has manually verified alternatives with supporting card excerpts.
Those labels are a lower bound on valid answers. The hard-constraint slice
matches the full snapshot on the specified task, license, parameter ceiling
and languages. Unknown sizes or languages cannot satisfy an explicit limit or
language. Named-model cases require the specified repository.

Verify the labels with `uv run python -m retrieval_holdout`. The CLI is offline
and expects the corpus from `uv run python ingest.py --from-snapshot`.
The snapshot SHA-256 used for the check was
`cf64e68bfb6e4da24a5f2f3233a3863e510b836ba150b46aa4a872a5754382f1`.
Use the original 300 queries to tune retrieval. Report the holdout by slice
and evaluate absent cases against the answer path's ability to decline.

## Remaining tasks after the holdout

- 4. Compare MiniLM with BGE-small and BGE-base at matched input budgets.
  Test cache separation and measure quality, runtime and memory.
- 5. Compare hybrid and rewrite variants on MiniLM and the best challenger.
  Test that combined queries retain exact identifiers and hard constraints.
- 6. Verify the finalists end to end with the same answer prompt. Use model-card
  evidence to judge recommendations and publish paired results.
- 7–8. Use the **Standard** tier for hard filters and no-match handling. Write
  acceptance tests before implementation and verify the app path separately.
- 9. Integrate the selected setup and check startup, constraints and no-match
  behavior on Minikube. Record the measurement and reproduction commands.

## Tasks 7 and 8 · Product acceptance criteria

Process tier **Standard** because the request path changes. Criterion tests are
written before implementation, and the Streamlit entry point is exercised
with an independent fixture corpus and a provider stub.

- F1. Apply explicit task, license, language and parameter limits before
  choosing the top five. A matching model outside the unfiltered list must be
  eligible. A missing value cannot satisfy an explicit filter.
- F2. With no eligible models, return no verified match without an API call.
  In the app, retain the applied filters in a visible summary for that result.
- F3. A model can explicitly decline even if search returned candidates. A
  claimed recommendation must be one of the eligible IDs supplied for that
  request. Reject invalid IDs and record an absent pick in monitoring without
  counting it as a recommendation.
- F4. In the normal app path, a verified pick remains linked in the result.
  A user can submit a subsequent query with different filters and get a
  separate result.


## Completion

Tasks 1–9 were checked on the branch. The [results and replay commands](retrieval-results.md)
record all six embedding trials, the cached hybrid and rewrite comparisons,
the paired answer evaluation, and the isolated Minikube smoke. The app uses
the compact MiniLM hybrid and the structured recommendation path. Local pytest
and Ruff passed with 63 tests. The smoke cluster used a dummy key and a test
provider, with the structured provider checked separately against the holdout.
