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

## Next tasks

- 3. Freeze a hand-written holdout for named models, natural-language tasks,
  hard constraints and absent matches. Verify labels against the pinned
  snapshot before using it for comparisons.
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
