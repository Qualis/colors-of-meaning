# Plan: Exact Earth-Mover distance over the colours a document uses

## Implementation Strategy

The change goes from the inside out, and the order matters:

1. **The calculator first.** Once `WassersteinDistanceCalculator` solves over used colours only,
   every consumer gets exact EMD at 0.1–0.25 ms per call without any other change: the API, the
   colour classifier and retriever, `compass`, `grounding`, `rate_distortion`, `query`, `compare`
   and `decode_image`. The defaults can only flip to exact after this lands. Flipped on today's
   full-palette calculator, the AG News colour cell alone would take about 6 h.
2. **Then the API handler.** It becomes `def`, so the now-fast query runs off the event loop.
3. **Then the gate.** Removing it orphans the rank-correlation port and adapter, which go with
   it.
4. **Then the proxy itself.** That means its choices and defaults, the configs, `bin/generate`,
   the recalibrated compass threshold and the `rate_distortion` cap.
5. **Then the reports.** `./bin/generate` regenerates the five that depended on the proxy.
6. **Then the prose and the docs guard.** They describe what now exists.

Every committed task ends green under the full `tox`, so each can be committed on its own.
Task 2 must stay stacked on task 1: reverting task 1 alone would leave the `def` handler running
full-palette solves in parallel worker threads, whose ~269 MB allocations stack.

Three decisions carry the design. They were settled by six independent investigations and a
completeness critic during specification (SPEC "Evidence"):

- **The restricted ground cost comes from `ot.dist` on the used colours, with same-colour entries
  set to zero.** It gives the same entries as today's stored matrix, so it changes none of today's
  exact numbers. Every change in a regenerated report therefore traces to the proxy's removal.
  `scipy` `cdist` is exactly symmetric but reorders near-ties. Slicing a stored matrix keeps the
  134 MB this spec removes.
- **Each side's used mass is renormalised, and POT's default marginal check stays on.** After
  renormalising, the check cannot fail. Leaving it on avoids depending on the `check_marginals`
  keyword, which `pyproject.toml` does not version-bound.
- **The orphaned `RankCorrelationCalculator` port and its Spearman adapter are deleted.** Their
  own tests keep them at 100% coverage, so the coverage gate would never flag them as dead.

No new source files. Deleted source modules:
- `infrastructure/ml/sliced_wasserstein_distance_calculator.py`;
- `domain/model/distance_fidelity.py`;
- `application/use_case/evaluate_distance_fidelity_use_case.py`;
- `domain/service/rank_correlation_calculator.py`;
- `infrastructure/evaluation/spearman_rank_correlation_calculator.py`.

Their four whole test files go too. New files: this spec pair only.

## Layer Changes

### Domain Layer (`src/colors_of_meaning/domain/`)
- Delete `model/distance_fidelity.py` and `service/rank_correlation_calculator.py`.
- `service/distance_calculator.py` is unchanged.

### Application Layer (`src/colors_of_meaning/application/`)
- Delete `use_case/evaluate_distance_fidelity_use_case.py`.
- In `use_case/evaluation_suite_use_case.py`:
  - delete the `DistanceFidelity` import (:11), `EvaluationCell.requires_fidelity` (:23),
    `UnfaithfulProxyError` (:37-43), `_unfaithful_reasons` (:46-52) and
    `_reject_unfaithful_scaled_cells` (:76-78);
  - change `execute(cells, fidelity)` to `execute(cells)`.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

`ml/wasserstein_distance_calculator.py`:
- Delete `_perceptual_cost_matrix` and `_build_perceptual_cost_matrix`. Add
  `self._palette_coordinates`, a (codebook size × 3) float64 array of `[l, a, b]`.
- Add a module-level helper `_used_colours_and_mass(histogram)`. It returns
  `np.flatnonzero(histogram)` and that support's mass divided by its sum.
- Add `_ground_cost_between(source_colours, target_colours)`. It computes
  `ot.dist(palette[source], palette[target], metric="euclidean")` as float64, then sets the
  entries where `source_colours[:, None] == target_colours[None, :]` to `0.0`. The distance from a
  colour to itself is zero.
- Both solves receive `(source_mass, target_mass, ground_cost)`:
  - exact: `ot.emd2(...)`;
  - entropic: `ot.sinkhorn2(..., reg, method="sinkhorn_log")`. Drop the `np.errstate` wrapper if
    the restricted Sinkhorn tests pass without it under `-W error`. Restricted weights are
    strictly positive, so `log(0)` no longer occurs (VERIFIED during specification).
- Keep the codebook-size check.
- In `_log_construction`, replace `cost_matrix_shape` with `palette_coordinates_shape`.
- Keep every method at xenon grade A.

Also:
- Delete `ml/sliced_wasserstein_distance_calculator.py` and
  `evaluation/spearman_rank_correlation_calculator.py`.

### Interface Layer (`src/colors_of_meaning/interface/`)

`api/controller/query_controller.py`
- `async def query_by_palette` becomes `def query_by_palette`, with the same name, so the
  `operationId` and `build/openapi.json` are unchanged.
- `query_by_palette_unavailable` stays `async`; it does no work.

`cli/eval_suite.py`
- Delete these imports:
  - `EvaluateDistanceFidelityUseCase`;
  - `ColoredDocument` and `EvaluationSample`, which only the gate used;
  - `DistanceFidelity`;
  - `SpearmanRankCorrelationCalculator`;
  - `SlicedWassersteinDistanceCalculator`;
  - `WassersteinDistanceCalculator`, which only the gate used.
- Delete the six fields at :91-96, and the functions `_encode_documents`, `_run_fidelity_gate`
  and `_fidelity_rows`.
- `distance` defaults to `"wasserstein"`.
- In `_build_cell`, drop `requires_fidelity`.
- In `_reproduce_command`, drop the `--fidelity-accuracy-delta` fragment.
- In `_report_lines`, `_write_report`, `_print_table` and `main`, drop the fidelity parameter and
  the gate section.
- The report header names the distance actually used, derived from `args.distance`:
  - under `wasserstein`, "Color rows are re-ranked by exact Earth-Mover distance over the
    colors each document uses." (American spelling, like every other report);
  - otherwise, the metric's own name, because `eval_suite` still accepts `jensen_shannon` and
    `sinkhorn`.
- The distance column prints `n/a` for cells whose method is not `color`.

`cli/eval.py`
- Drop `"sliced"` from `DistanceChoice` (:66), and drop its import and factory branch.

`cli/rate_distortion.py`
- Drop `"sliced"` from `RateDistortionDistance` (:82), and drop its import and factory branch.
- `max_samples` defaults to `1000` (:132).

`cli/compare_objectives.py`
- `distance` defaults to `"wasserstein"` (:121).

`cli/compass.py`, `cli/grounding.py`, `cli/generate.py`
- `metric: Literal["jensen_shannon", "exact"] = "exact"`.
- Drop the proxy import and its factory branch.

### Shared Layer (`src/colors_of_meaning/shared/`)
- `synesthetic_config.py`: the `CompassConfig.metric` (:69) and `GroundingConfig.metric` (:89)
  defaults become `"exact"`.

### Outside `src/`

`bin/generate`
- `stage_eval_suite`: `--distance wasserstein`; drop `--fidelity-accuracy-delta 0.0`.
- `stage_rate_distortion`: `--distance jensen_shannon wasserstein` and `--max-samples 1000`.
- `stage_structure_objective`: `--distance wasserstein`.
- `stage_compass`: `--metric exact --drift-threshold 48.2`.
- `stage_grounding`: `--metric exact`. `--threshold 25.0` stays.
- `stage_description` for rate-distortion (:61): "(long-running: 6 sweep cells)". It runs 2
  distances × 3 seeds instead of 3 × 3.

`configs/agnews_full.yaml`, `configs/imdb_run.yaml`, `configs/newsgroups_run.yaml`
- `distance.metric: wasserstein`. They are edited, not deleted: deleting the two unreferenced run
  configs is unrelated cleanup.

`tox.ini`
- The `[testenv:eval_suite]` description drops "fidelity-gated".

`reports/`
- Regenerated in task 5.

`README.MD`
- Results intro (:30-32): "re-ranked by exact Earth-Mover distance over the colors each
  document uses".
- Requote the table and the prose numbers (:34-54) from the regenerated `eval_results.md`.
- Delete the proxy-and-gate paragraph (:58-61).
- Structure-objective accuracies (:76, :140-144): requote from the regenerated report.
- Rate–distortion paragraph (:94-102): requote at 1,000 samples. In its command (:108), remove
  the third distance from `--distance` (leaving `jensen_shannon wasserstein`), and change
  `--max-samples 200` to `--max-samples 1000`, matching `bin/generate`.
- Compass command (:295): `--metric exact --drift-threshold 48.2`.
- Grounding numbers (:300-301): 13.35 and 85.62. Grounding command (:304): `--metric exact`.
- Book paragraph (:312-313): drop "coherence 5.6–18.2 against a threshold of 25" and keep "zero
  regenerations and zero flags".
- "Reproducing the results" (:333-358):
  - keep the training commands and ρ −0.3904;
  - describe `dataset.max_samples: 400` as the training-set size of the shipped `projector.pth`,
    and as the default sample cap of `eval` and `compare_objectives` when `--max-samples` or
    `--train-samples` is omitted;
  - delete the 400-sample evaluation numbers and their `eval` commands;
  - the `eval_suite` command drops `--distance` and the gate sentence.
- New prose must avoid the retired tokens even when it explains the change (the spec 027 lesson).

`docs/design.md`
- Port table (:41): drop the proxy name.
- Row :45: remove `RankCorrelationCalculator` and `spearman_rank_correlation_calculator`, leaving
  `| MetricsCalculator | sklearn_metrics_calculator |`.
- Module map (:82): drop "rank correlation" from the `infrastructure/evaluation/` entry.
- :104-107: replace "under both Wasserstein distances" with "under exact Earth-Mover distance".
  Then check, in the regenerated 1,000-sample `reports/rate_distortion.md`, that the exact peak
  is still at 12 bits and the Jensen-Shannon peak still at 9, and reword if either moved. Keep
  the guard-required wording: no "12 bits buys perceptual fidelity".
- Module map: drop `DistanceFidelity` (:63) and "distance fidelity" (:73).
- Replace "Why a sliced proxy" (:127-131) with "Why exact transport is cheap". Documents use a few
  colours, so the transport problem is solved over those colours only, with the ground cost built
  from their Lab coordinates. Values match the full-palette solve to about 1e-13, and no 4,096²
  matrix is stored.
- :144: drop "and for the fidelity gate".
- Keep `Wasserstein-1`.

`docs/cli.md`
- eval `--distance` choices (:138).
- The eval example (:131) that uses `configs/agnews_run.yaml` gains `--max-samples 4000`.
- eval_suite (:150-168): the gate prose and the six options go; the default is `wasserstein`.
- rate_distortion (:200-201): its choices, and the default `--max-samples` of `1000`.
- compare_objectives (:232): the default is `wasserstein`.
- compass (:419-425):
  - example: `--metric exact --drift-threshold 48.2`;
  - choices and default `exact`;
  - the calibration rule: the midpoint between the off-key beat's coherence and the highest
    in-topic coherence under the shipped metric. Say that the 25.0 default is uncalibrated.
- grounding (:439-443) and generate (:472): choices and default `exact`.
- `--fidelity-accuracy-delta` needs no doc change, because it was never documented.

`.specs/ROADMAP.md`
- After the 042 paragraph, add a new blockquote paragraph: "`043` computes exact Earth-Mover
  distance over only the colours each document uses, retires the approximation and its gate,
  recalibrates the compass demo threshold on the exact scale, and moves the palette query off the
  event loop."

`.claude/CLAUDE.md:264` and the scaffolder reference
(`.claude/skills/hexagonal-architecture-scaffolder/references/existing-feature-example.md:99,117`)
- Approved (SPEC Decisions, item 5): show `def query_by_palette`, and replace the deleted proxy
  class name with `WassersteinDistanceCalculator`.

## Dependency Injection
- None. `api/main.py`'s factory still builds `WassersteinDistanceCalculator`.

## Task List

Every task is TDD:
1. Write the tests.
2. Watch the behavioural ones fail on the current code for the stated reason.
3. Implement.
4. Run the full `tox`.

Work on branch `043-exact-emd-over-used-colours`, cut from `main` after PR #24 merges. Make one
commit per task with a conventional-commit subject and no `Co-Authored-By` trailer, and merge
through a pull request so `pr-gate.yml` runs. Commit 1 also adds this spec pair.

0. [ ] **Baseline under the current lock** (no commit).
   - In a scratch clone of the pre-change tree, run `./bin/generate --only eval-suite` (about
     40 min). Give the clone read access to the git-ignored `artifacts/`.
   - Diff the clone's `reports/eval_results.md` against the committed one, in every column except
     `seconds`. The provenance line is expected to read `POT 0.9.7.post1`. Any other difference is
     lock drift, not this spec, and is recorded in the SPEC.
   - This closes the one gap specification left: the AG News proxy row's re-run timed out.
   - Compass, grounding, every `rate_distortion` diagnosis cell, and the IMDB and 20 Newsgroups
     rows already reproduce exactly (VERIFIED).
1. [ ] **infrastructure: exact transport over used colours.**
   - Tests first, in `test_wasserstein_distance_calculator.py`. Use small codebooks and an inline
     full-palette reference built from the same `ot.dist` and `ot.emd2` calls, compared with a
     tolerance, never a pinned float.
   - RED on the current code:
     - `test_should_pass_only_used_colours_to_the_transport_solver_when_documents_are_sparse`:
       a spy wrapping the calculator module's `ot.emd2` records the cost shape. Today it is
       512 × 512.
     - `test_should_compute_no_cost_matrix_when_constructed`: a spy wrapping `ot.dist` sees no
       call. Today it sees one. This replaces
       `test_should_build_perceptual_cost_matrix_once_and_reuse_across_calls` (:83-92), whose
       behaviour is gone.
     - `test_should_compare_documents_when_masses_differ_within_domain_tolerance`: two valid
       `ColoredDocument`s with masses 1 − 9e-6 and 1 + 9e-6. Today POT raises `AssertionError`.
     - `test_should_pass_only_used_colours_to_the_entropic_solver_when_regularised`: a spy on
       `ot.sinkhorn2`.
     - `test_should_log_palette_coordinates_shape_when_constructed`: patches the module's
       `logger`, constructs on an 8-colour grid, and asserts that the info call's `extra` reports
       `palette_coordinates_shape` (8, 3). Today the key is `cost_matrix_shape`. The existing
       called-once log test stays as it is.
     - `test_should_outpace_full_palette_transport_when_documents_use_one_or_three_colours`:
       marked `benchmark`, following `test_jensen_shannon_distance_calculator.py:217`.
       - It uses the 4,096-colour grid and times at least ten pairs.
       - It requires at least 20× against the inline full-palette reference, whose 4,096² matrix
         it builds once.
       - The margin measured about 120–140× on a quiet VM and about 90× under coverage tracing.
   - Guards, which pass on the old code and kill the mutants named:
     - `test_should_match_full_palette_transport_when_documents_use_few_colours`: a 512-colour
       grid, documents of 1, 3, 30 and 300 sentences, within 1e-9.
     - `test_should_match_full_palette_transport_when_palette_is_scattered`: a seeded random
       64-colour palette with 30- and 300-sentence documents, within 1e-9.
     - `test_should_return_exactly_zero_when_documents_are_identical_on_a_scattered_palette`:
       300-sentence documents on the same palette.
     - `test_should_match_full_support_sinkhorn_when_regularisation_converges`:
       - the 3-colour codebook, `sinkhorn_reg=10.0`, and a pair that shares a colour and has an
         empty bin: `[0.5, 0.5, 0]` and `[0, 0.3, 0.7]`;
       - absolute tolerance 1e-9 (the measured difference is 0.0 at reg 10; at reg 1 it does not
         hold);
       - the inline full-support reference keeps `with np.errstate(divide="ignore"):`, because its
         zero bins hit `log(0)` under `-W error`. Dropping the wrapper applies only to the
         calculator's restricted solve.
   - Mutant check, run once and not committed: remove the same-colour zeroing and confirm that both
     scattered guards fail. Seed the palette so that they do.
   - Implement as in Layer Changes.
2. [ ] **api: run the palette query off the event loop.**
   - Test first, in `test_query_controller.py`:
     `test_should_answer_liveness_when_a_palette_query_is_in_progress`.
     - Build the test app with both `create_query_controller(use_case, corpus)` and
       `create_health_controller(health)`. `health` is a `Mock(spec=HealthUseCase)` whose
       `check_liveness` returns `HealthResult(HealthStatus.HEALTHY)`. The existing
       `_create_test_app` mounts only the query router, so `/health/live` would 404 there.
     - The fake use case's `execute` sets `started`, then waits on `release.wait(timeout=5)`.
     - Create both threads with `daemon=True`. Inside `with TestClient(app) as client:`, in this
       order:
       1. start thread A (POST `/query/palette`);
       2. `started.wait(timeout=5)`;
       3. start thread B (GET `/health/live`, recording the status code);
       4. `B.join(timeout=1)`, then record `liveness_answered`: B has finished with status 200;
       5. `release.set()`;
       6. `A.join(timeout=5)` and `B.join(timeout=5)`.
     - The single `assert liveness_answered` comes after the `with` block. Asserting before
       releasing leaves requests in flight when `TestClient.__exit__` joins its portal thread with
       no timeout. That intermittently hangs, and raises a thread-exception error under
       `-W error`.
     - The prototype in this order fails on the current `async def`, passes with `def`, and is
       deterministic under `-W error` (VERIFIED).
   - Implement: `def`.
   - Check that `build/openapi.json` is byte-identical: compare the file the tox run writes before
     and after.
3. [ ] **remove the fidelity gate.**
   - Delete four modules: `DistanceFidelity`, `EvaluateDistanceFidelityUseCase`, the
     rank-correlation port and its Spearman adapter.
   - Delete their three test files: `test_distance_fidelity.py` (13 tests),
     `test_evaluate_distance_fidelity_use_case.py` (9) and
     `test_spearman_rank_correlation_calculator.py` (4).
   - Delete the archon rule `test_should_confine_spearman_rank_correlation_scipy_to_infrastructure`
     (`test_synesthetic_architecture.py:322-331`).
   - Edit `test_evaluation_suite_use_case.py`:
     - delete 4 tests (:93, :99, :110, :121);
     - drop the `_fidelity(...)` argument from the 12 `execute` calls;
     - rename :77, which ends `…when_proxy_is_faithful`;
     - delete the `_fidelity` helper;
     - in `_cell`, remove `requires_fidelity` and change the `distance` default to
       `"wasserstein"`.
   - Edit `test_eval_suite.py`:
     - delete 8 tests (:105, :110, :149, :269, :307, :336, :341, :497);
     - edit 7 (:226, :289, :369, :380, :462, :467, :472);
     - rename :462, `test_should_write_report_when_proxy_is_faithful`, to
       `test_should_write_report_when_cells_are_evaluated`;
     - delete the `_fidelity` helper and the `DistanceFidelity`, `_fidelity_rows`,
       `_run_fidelity_gate` and `UnfaithfulProxyError` imports;
     - remove `requires_fidelity` from `_evaluated_cell`, `_method_cell`,
       `_retrieval_evaluated_cell` and `_tfidf_skipped_cell`, and change their `distance` from
       `"sliced"` to `"wasserstein"`;
     - drop the gate patch and the `fidelity` parameter from `_run_main`.
   - New RED tests, whose names and assertions avoid the retired tokens so the acceptance greps
     stay clean:
     - `test_should_follow_provenance_with_results_when_writing_the_suite_report`: the first
       section heading after the provenance line is `## Results`;
     - `test_should_emit_only_run_flags_when_building_the_reproduce_command`: asserts the exact
       expected command string;
     - `test_should_report_no_distance_when_method_is_not_color`: asserts the `n/a` cell;
     - `test_should_name_jensen_shannon_in_the_header_when_suite_ranks_by_jensen_shannon`: the
       header does not claim Earth-Mover distance for a `jensen_shannon` run.
   - `bin/generate`: drop `--fidelity-accuracy-delta 0.0`. `tox.ini`: the description.
4. [ ] **remove the proxy; flip defaults; lift the `rate_distortion` cap.**
   - Delete the proxy module and `test_sliced_wasserstein_distance_calculator.py` (10 tests).
   - Delete one test each in `test_eval.py:415`, `test_compass.py:97`, `test_generate.py:130`,
     `test_grounding.py:132` and `test_rate_distortion.py:98`.
   - Drop the proxy's case from `test_distance_calculator_batch_contract.py`.
   - Re-point the archon rule at `test_synesthetic_architecture.py:278` as
     `test_should_confine_wasserstein_optimal_transport_to_infrastructure`, matching
     `infrastructure.ml.wasserstein_distance_calculator`, `.should_import("ot")`.
   - Re-point the narrative-arc and grounding use-case tests' seeded helpers to
     `WassersteinDistanceCalculator`. All 19 pass that way (VERIFIED).
   - New or changed default tests, each RED on the current code:
     - `EvalSuiteArgs().distance` and `CompareObjectivesArgs().distance` are `"wasserstein"`;
     - `CompassArgs().metric`, `GroundingArgs().metric` and `GenerateArgs().metric` are
       `"exact"`;
     - `CompassConfig().metric` and `GroundingConfig().metric` are `"exact"`, replacing
       `test_synesthetic_config.py:431,570`;
     - `RateDistortionArgs().max_samples` is `1000`;
     - rename `test_grounding.py:84` to `test_should_default_to_the_exact_metric_when_no_metric_is_given`.
   - In `test_should_load_compass_from_yaml` and `test_should_load_grounding_from_yaml`, change the
     YAML fixture to `metric: jensen_shannon` and assert that value. With `exact` as the default,
     loading `metric: exact` would no longer show that the key is read.
   - Edit the three YAML configs and the remaining `bin/generate` flags, including 48.2, 1000 and
     the rate-distortion stage description.
   - Run `rm -rf /tmp/.tox build dist src/*.egg-info` before this task's `tox`. Deleted modules
     otherwise come back from the stale `build/lib` and the non-editable install, and fake
     coverage and archon failures.
5. [ ] **reports: regenerate the five proxy-dependent reports.**
   - `./bin/generate --only eval-suite --only rate-distortion --only structure-objective
     --only compass --only grounding`, in the background (about 2.5–3.5 h).
   - Stop and ask the user if `structure_objective.md`'s adoption verdict differs from the
     committed one.
   - Compare every ρ column of the regenerated `structure_objective.md` with the committed one.
     ρ does not depend on the histogram distance, so any change is lock drift; record it in the
     SPEC. If ρ moved, treat that report's accuracy deltas as drift plus metric, and requote
     README.MD:71-73 and :142-143 and `docs/design.md`'s ρ figures in task 6.
   - Check that compass flags exactly the off-key beat and grounding keeps both verdicts.
   - Check that the `eval_results.md` colour rows match the SPEC's measured exact values (0.8157,
     0.5333, 0.1783), apart from the lock drift task 0 recorded.
   - Commit only the five reports and their three figures. `git status` must show nothing else
     changed.
6. [ ] **docs: README, design, CLI reference, roadmap and the retired-terms guard.**
   - Test first, in `test_docs_claims_consistency.py`, following `RETIRED_AUTHENTICATION_TERMS`:
     - a `RETIRED_DISTANCE_PROXY_TERMS` tuple, matched case-insensitively: `sliced`,
       `fidelity gate`, `fidelity-gated`, `--fidelity-`, `DistanceFidelity`, `distance fidelity`,
       `~92 ms` and `~200×` (the last two anchored on the tilde, so that new measured figures
       such as "130–200× faster" do not trip them);
     - three tests, one each for README, `docs/cli.md` and `docs/design.md`, each RED today.
   - Edit the prose as in Layer Changes, quoting every number from the task 5 reports.
   - Edit the two `.claude/` files (approved).
   - At the end of this task, the acceptance greps below print nothing. Every earlier task's
     leftovers have a committing home here at the latest.
7. [ ] **verify end to end** (no commit).
   - Run `rm -rf /tmp/.tox build dist src/*.egg-info`, then `tox`. All gates must pass at 100% coverage.
   - Repeat with `artifacts/` and `documents/` hidden, as CI sees the repository; 4 skips are
     expected.
   - Run the acceptance greps below.
   - Run every README and `docs/cli.md` command this spec touched, as written. Compass and
     grounding must reproduce their committed reports.
   - Re-check the committed 200-sample exact rows with the new calculator. Run
     `tox -e rate_distortion -- --dataset ag_news --budgets 2 4 8 16 --methods color_vq
     --with-accuracy --distance wasserstein --seeds 42 43 44 --max-samples 200 --config
     configs/base.yaml`, with `--output-path` and `--figure-path` in the scratch directory.
     Require the wasserstein rows to read 0.6483, 0.7217, 0.7883 and 0.8050 (sd 0.0252, 0.0126,
     0.0029 and 0.0087).
   - API, on a real uvicorn:
     - In a scratch working directory, build the synthetic corpus: 2,000 documents of 3 random
       codes each, via `ColoredDocument.from_color_sequence` over the 4,096-colour grid with
       `numpy.random.default_rng(0)`.
     - Pickle it to `artifacts/encoded/test_documents.pkl`, alongside `codebook_4096`, and start
       uvicorn there.
     - Time one-colour and five-colour queries.
     - Time `/health/live` during a query.
     - Record steady and peak RSS, against the SPEC's table.
   - Calculator: construction time, and the per-call cost on AG News, IMDB and 20 Newsgroups
     documents.
   - Recount the tests: 2,077 collected on the 042 tip, minus the 55 deleted, plus the new ones.
     The 55 are:
     - task 3: 39 (26 in the three deleted files, 4 + 8 in the suite tests, 1 archon rule);
     - task 4: 16 (10 in the deleted file, 5 CLI tests, 1 batch-contract case).

     The proxy's archon rule is re-pointed rather than deleted.
   - Update the SPEC's "Verification of the implementation" section.

Acceptance greps, run from the repository root:

```bash
G=':!tests/colors_of_meaning/shared/test_docs_claims_consistency.py'
git grep -n -i 'sliced' -- . ':!.specs' "$G"
git grep -n -i 'fidelity' -- . ':!.specs' "$G" \
  ':!tests/colors_of_meaning/infrastructure/visualization/test_pillow_data_image_codec.py'
git grep -n -E 'UnfaithfulProxy|requires_fidelity|threshold[-_]spearman|max[-_]accuracy[-_]delta|accuracy_delta' -- . ':!.specs'
git grep -n -E 'RankCorrelationCalculator|rank_correlation_calculator' -- . ':!.specs'
git grep -n -E '~92 ms|~200×|cost_matrix_shape' -- . ':!.specs' "$G"
git ls-files | grep -i -E 'sliced|fidelity'
```

Each must print nothing.

Coverage of the acceptance criteria:

| Criterion | Task |
|---|---|
| used-colour solve, no stored matrix, equivalence, zero self-distance, mass tolerance, Sinkhorn, benchmark | 1 |
| committed exact rows reproduce | 7 |
| gate and orphaned port removed, suite signature, options, `n/a` column | 3 |
| proxy choices, defaults, configs, `bin/generate`, greps | 4, 7 |
| compass 48.2, grounding 25 | 4, 5, 6 |
| uncalibrated 25.0 defaults documented | 6 |
| `rate_distortion` 1,000 | 4, 5 |
| 400-sample headline retired, training pin kept | 6 |
| `eval_suite` budgets and shortlist unchanged | no change |
| liveness during a query, OpenAPI unchanged | 2 |
| query latency and memory | 7 |
| five reports, structure verdict, lock drift | 0, 5 |
| docs and guard | 6 |
| tox | every task |

## Testing Strategy
- One assertion per test, `test_should_<behaviour>_when_<condition>` names, `assertpy` for
  entity-style tests, plain `assert` and `pytest.raises` for the numerical ones.
- RED before GREEN for every behavioural test. The equivalence and zero-distance guards in task 1
  are the stated exceptions: they pin behaviour the old code already had, and each kills a named
  mutant.
- No float is pinned bit-exactly. CPUs differ in the last bits (the 2026-11 CI lesson), so every
  equivalence test compares against an inline reference with a tolerance.
- No test builds a 4,096² matrix except the single benchmark, which builds one.
- The benchmark test runs in tox and CI (`tox.ini:37` passes `-m ""`). Its 20× floor sits far
  below the measured margin: about 120–140× on a quiet VM, and about 90× under coverage tracing.
- The API test uses `TestClient` in-process with events and bounded joins. No wall-clock
  assertion.
- Iterate against `/tmp/.tox/default` with `PYTHONPATH=src`, with a non-editable reinstall for
  mypy. Finish every task with a plain `tox`, and after any module deletion first run
  `rm -rf /tmp/.tox build dist src/*.egg-info`.
- xenon grade A also covers the tests, so keep test helpers small.

## Observability Plan
- The construction log keeps its correlation id and replaces `cost_matrix_shape` with
  `palette_coordinates_shape`.
- The gate's "Measured distance proxy fidelity against exact transport" log goes with the gate.
- No new log lines. The missing log handler is the later logging fix.

## Risks and Mitigations
- **Risk:** lock drift since the reports were generated is mistaken for the metric's effect.
  **Mitigation:** task 0 runs the pre-change suite under the current lock and records every
  difference before anything changes.
- **Risk:** `structure_objective`'s downstream rows move enough to flip the pre-registered
  adoption verdict. **Mitigation:** it is unlikely, because the margin is 10.5 points against a
  1.0-point guard. If it happens, task 5 stops and the user decides; changing the shipped
  projector is out of scope.
- **Risk:** the 48.2 compass threshold is calibrated on one outline. **Mitigation:** the rule is
  written down, and `docs/cli.md` says it is a demo calibration, not a constant. The 25.0 default
  is documented as uncalibrated. A relative rule is a recorded follow-up.
- **Risk:** a user's scripted `--distance sliced` or `--metric sliced` now exits 2, and an omitted
  flag silently switches to exact. **Mitigation:** tyro's "Invalid choice" message names the
  valid options. `docs/cli.md` and the README carry the new defaults and the threshold rule.
- **Risk:** restricted EMD becomes slow for very diffuse documents: 0.55 s per call with 2,000
  colours per side. **Mitigation:** no committed evaluation comes close; the largest support in a
  committed cell is 162 colours (20 Newsgroups), a few milliseconds per call. At full support (about
  4,096 colours per side) it is roughly 10–40% slower than today, because the ground cost is built
  per call. Only the API's unreachable empty-palette fallback produces that.
- **Risk:** the benchmark test is flaky under CI load. **Mitigation:** the floor is 20× against a
  measured 120–140× quiet and about 90× under coverage, on a workload whose reference cost is dominated by the 4,096² solve.
- **Risk:** deleted modules come back from a stale tox install and fake failures.
  **Mitigation:** run `rm -rf /tmp/.tox build dist src/*.egg-info` before the final `tox` of every
  deleting task.
- **Risk:** the `def` handler shares AnyIO's 40-token pool with the `def` liveness handler.
  **Mitigation:** queries take about 0.2 s at 2,000 documents. The limit is documented in the
  SPEC and recorded with the health-check follow-up.
- **Risk:** report regeneration takes hours on a shared VM. **Mitigation:** task 5 runs in the
  background. Each stage writes only its own report, and a failed stage can be re-run alone with
  `--only <stage>`.
