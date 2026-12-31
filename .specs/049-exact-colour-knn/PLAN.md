# Plan: Exact colour-histogram k-NN in evaluation

## Implementation Strategy

The work moves inside out. First the domain port learns to rank references. Then each distance
calculator gets its own exact search: Jensen-Shannon and cosine together, then Earth-Mover with
Sinkhorn. Then the core switches over, along with the classifier, retriever and generated report
wording. Then the docs. Last, the reports are regenerated.

Tests come first in every commit. The three regression tests are written against the core's
public API before the core changes. They run unchanged against c05b7b6's source and must fail
there, and that failure is recorded (V1). For that to work, the core's test module imports only
names that exist at c05b7b6: its exactness oracle is built from `compute_distance_matrix` and
`np.lexsort`, not from the new domain function.

Each commit leaves `tox` green. Commits 1–3 add searches that nothing uses yet, and commit 4 wires
them in. Committed reports are regenerated once, in commit 7. Until then
`reports/eval_results.md` and `reports/documents_authorship.md` still carry the shortlist
sentence. No test reads the report values that change
(`tests/colors_of_meaning/test_bin_generate_commands.py:398-403` reads only the manifest's
distance), and the doc guard covers README.MD and `docs/` only.

Commits are built as tree snapshots, as in specs 047 and 048:
- each is gated with the CI toolchain (tox 4.71.1, tox-uv 1.40.1, uv 0.14.0, Python 3.11) and
  `shellcheck -x ./*.sh bin/*`;
- the gate runs in a clean worktree without `artifacts/` or `documents/`, so "4 skipped"
  reproduces CI;
- the final tree also passes `bin/test` in the arm64 builder image (`--pull never`);
- nothing is committed until the owner has seen every tree.

No new source files, and no new test files. The regression and property tests go into the
existing `test_color_histogram_retrieval_core.py`, the calculator-level contract into the
existing `test_distance_calculator_batch_contract.py`, and the `hnswlib` rule into the existing
`test_synesthetic_architecture.py`.

## Layer Changes

### Domain Layer (`src/colors_of_meaning/domain/`)

- `service/distance_calculator.py`:
  - `RankedReferences = List[Tuple[int, float]]`;
  - `nearest_by_distance_then_index(distances, k, reference_indices=None)`;
  - the `NearestReferenceSearch` ABC with `nearest(query, k)`;
  - `ExhaustiveNearestReferenceSearch`;
  - `DistanceCalculator.index_references(references)`.

### Application Layer (`src/colors_of_meaning/application/`)

- No change.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

- `ml/jensen_shannon_distance_calculator.py`: `PreparedJensenShannonSearch`, `index_references`.
- `ml/cosine_histogram_distance_calculator.py`: `PreparedCosineReferences`, the vectorised
  `compute_distance_matrix`, `PreparedCosineSearch`, `index_references`.
- `ml/wasserstein_distance_calculator.py`: `distance_between_supports`, `BOUND_TOLERANCE`,
  `LowerBoundedEarthMoverSearch` with its bound helpers, `SINKHORN_SHORTLIST_SIZE`,
  `SinkhornShortlistSearch`, `index_references`.
- `ml/distance_calculator_factory.py`: re-exports `SINKHORN_SHORTLIST_SIZE`.
- `evaluation/color_histogram_retrieval_core.py`, `color_histogram_classifier.py`,
  `color_histogram_retriever.py`.

### Interface Layer (`src/colors_of_meaning/interface/`)

- `cli/eval_suite.py`, `cli/authorship.py`: the ranking, vote and memory sentences.

### Shared Layer (`src/colors_of_meaning/shared/`)

- No change.

### Outside `src/`

- README.MD, `docs/design.md`, `docs/cli.md`, `.specs/ROADMAP.md`, `bin/generate:528-531`, and
  the regenerated reports.

## Dependency Injection

No container change. The core keeps receiving its `DistanceCalculator` and asks it for a search.

## Commits

| # | Subject |
|---|---|
| 1 | `feat(distances): let a distance calculator rank its references exactly` (also adds this SPEC.md and PLAN.md, as specs 044–048 did) |
| 2 | `feat(distances): rank Jensen-Shannon and cosine references against a prepared batch` |
| 3 | `feat(distances): find exact Earth-Mover neighbours by lower bounds and shortlist Sinkhorn on them` |
| 4 | `fix(evaluation): rank colour histograms exactly instead of through an HNSW shortlist` |
| 5 | `docs: describe exact colour k-NN and its tie rule` |
| 6 | `fix(evaluation): spawn the scaling sweep's workers instead of forking them` (added during implementation, Decision 14) |
| 7 | `fix(reports): regenerate the reports exact colour k-NN changes` |

## Task List

Line numbers are at c05b7b6.

1. [ ] **The port can rank** (commit 1)
   - Tests first, `tests/colors_of_meaning/domain/service/test_distance_calculator.py`:
     - `nearest_by_distance_then_index` orders by distance, then index;
     - it keeps the lower index on an exact tie;
     - it returns `min(k, n)` pairs, and nothing for `k = 0` or `k = -1`;
     - it maps positions through `reference_indices` when they are given, and then breaks a
       distance tie by the reference index, not the position: a case with non-monotone
       `reference_indices` and a tie expects the lower reference index first;
     - `index_references` on the test double `FirstBinGapDistanceCalculator` returns an
       `ExhaustiveNearestReferenceSearch` whose `nearest` equals the stable sort of
       `compute_distance_matrix([query], references)[0]`;
     - `index_references([])` gives a search whose `nearest` returns `[]`.
   - `domain/service/distance_calculator.py`: add the alias, the function
     (`np.lexsort((indices, distances))[: max(k, 0)]`, where `indices` is `reference_indices` when
     given and the positions otherwise), the ABC, the exhaustive search and the concrete
     `index_references`. The ABC keeps `compute_distance` and `metric_name` as the only
     abstract methods.

2. [ ] **Prepared Jensen-Shannon and cosine searches** (commit 2)
   - Tests first.
   - `test_jensen_shannon_distance_calculator.py`:
     - each `PreparedJensenShannonSearch.nearest` row is bit-identical (`np.array_equal`) to the
       same row of `compute_distance_matrix(queries, references)`, for blocks larger and smaller
       than `QUERY_CHUNK_SIZE`;
     - it rejects a query with another bin count, with the existing message;
     - `index_references` rejects mismatched references.
   - `test_cosine_histogram_distance_calculator.py`:
     - the vectorised matrix agrees with per-pair `compute_distance` within the batch contract's
       tolerance, including identical documents (distance clipped to 0) and disjoint ones;
     - it returns an empty `(0, n)` array for no queries and `(m, 0)` for no references;
     - equal distances come out exactly equal in the two cases checked: one-hot references on
       equally weighted query colours, and references that share no colour with the query;
     - each search row is bit-identical to the matrix row;
     - `nearest` rejects a query with another bin count, with the existing message;
     - `index_references` and `compute_distance_matrix` reject references of mixed bin counts.
   - `test_distance_calculator_batch_contract.py`, the calculator-level exactness contract: for
     each of the three calculators, `index_references(references).nearest(query, k)` equals the
     first `max(k, 0)` of the stable sort of `compute_distance_matrix([query], references)[0]`.
     The references have duplicates, k runs from −1 to len + 2, and a Hypothesis case on the
     8-colour grid covers it. `index_references([])` returns `[]` for every k. The k-range and
     empty cases also run `WassersteinDistanceCalculator(CODEBOOK, sinkhorn_reg=1.0)`: these
     corpora have fewer than 100 distinct histograms, where the Sinkhorn search equals exhaustive
     ranking.
   - `ml/jensen_shannon_distance_calculator.py`:
     - `PreparedJensenShannonSearch(calculator, references)` builds one
       `SmoothedHistogramBatch` (`:46-58`), which holds references to the histograms, not copies;
     - `nearest` calls `calculator._distance_block([query], batch)[0]` through a public
       `distances_to_prepared(query, batch)`;
     - `index_references` rejects mismatched bins, as `:102` does, and handles no references.
   - `ml/cosine_histogram_distance_calculator.py`:
     - `PreparedCosineReferences` holds a `scipy.sparse.csr_array` of the histograms, each
       document's mass and its smoothed norm;
     - one function computes a query's distances against it:
       `1 − (q·r + ε(Σq + Σr) + nε²) / (‖q̃‖‖r̃‖)`, clipped to `[0, 2]` as scipy's `cosine`
       does;
     - `compute_distance_matrix` returns an empty array for empty inputs, and otherwise stacks
       that function's rows;
     - `PreparedCosineSearch.nearest` uses it;
     - `compute_distance` (`:11-23`) is unchanged.
     - The scipy import carries `# type: ignore`, as at `:1`.

3. [ ] **Exact Earth-Mover search and the Sinkhorn shortlist** (commit 3)
   - Tests first, `test_wasserstein_distance_calculator.py`:
     - `distance_between_supports` equals `compute_distance` bit for bit;
     - a Hypothesis property on random palettes: `lower_bounds(q)[r] ≤ compute_distance(q, r) +
       BOUND_TOLERANCE` for every reference. The palettes include near-coincident colour pairs at
       the Lab extremes, e.g. near (100, ±127, ±127), 2e-6 to 8e-6 apart, and k-means-like
       irregular palettes;
     - each of the axis-marginal and relaxed bounds is a lower bound on its own, and the larger
       of the two is used, with one constructed case per side (grounding's `{0,2}` vs `{2,4}`:
       W1 34.0, centroid 34.0, RWMD 17.0);
     - `nearest` equals exhaustive ranking on corpora with ties at the k-th distance;
     - once k references are held, it stops at the first reference in ascending (bound, index)
       order whose bound exceeds the k-th distance plus `BOUND_TOLERANCE`. This is checked by
       counting `distance_between_supports` calls on a corpus whose far references have large
       bounds;
     - `nearest` returns `[]` for `k ≤ 0` and for no references;
     - under `sinkhorn_reg`, `index_references` returns a `SinkhornShortlistSearch`, whose
       `nearest` returns `[]` for `k ∈ {−1, 0}` before running the exact search, and for no
       references:
       - with 100 or fewer distinct references it equals the exhaustive Sinkhorn ranking, on a
         small corpus;
       - with more, it scores only the documents among the exact Earth-Mover top
         `max(k, SINKHORN_SHORTLIST_SIZE)` distinct histograms, checked by the set of references
         it passes to the Sinkhorn transport. That corpus is at least 101 one-hot references on a
         512-colour grid (`bins_per_dimension=8`), where one Sinkhorn solve costs about 0.2 ms,
         so the test stays well under a second;
     - a query from another codebook is rejected by `nearest`, and references from another
       codebook by `index_references`, each with the existing message.
   - `ml/wasserstein_distance_calculator.py`:
     - `compute_distance` (`:42-47`) delegates to `distance_between_supports(source, target,
       transport)`, where `transport` defaults to the calculator's own;
     - `LowerBoundedEarthMoverSearch`:
       - prepares ragged supports and per-axis level tables once;
       - `lower_bounds(query)` is `max(axis-marginal, relaxed)` from the prototype, vectorised
         per query;
       - `nearest` walks references in `np.argsort(bounds, kind="stable")` order, i.e. (bound,
         index). Once it holds k references it stops at the first whose bound exceeds the k-th
         best distance plus `BOUND_TOLERANCE = 1e-4`, keeping the best list ordered by
         (distance, index);
     - `SinkhornShortlistSearch` runs the exact search with exact transport for
       `max(k, SINKHORN_SHORTLIST_SIZE)` references, scores those with Sinkhorn, and orders by
       (Sinkhorn distance, index);
     - each helper stays at xenon grade A.

4. [ ] **The core ranks exactly** (commit 4)
   - Tests first.
   - `test_color_histogram_retrieval_core.py`, from the investigation's
     `test_color_histogram_retrieval_core_exactness.py`, adapted to the existing stubs. The
     module imports only names that exist at c05b7b6 (see Implementation Strategy):
     - the three regression tests (island of 200 identical, island of 200 distinct
       near-duplicates, Jensen-Shannon `k=3` vote). Before the core changes they are run against
       c05b7b6's source and must fail; verification step V1 records that run;
     - the Hypothesis ranking contract (SPEC "Exact neighbours"), with `num_candidates` removed
       from the strategy and k from −1. Its oracle slices `[: max(k, 0)]`, where the
       investigation's slices `[:k]`. The investigation's exact-cosine-shortlist contract is
       dropped;
     - grouping identical histograms leaves the ranking unchanged on corpora that are all
       duplicates, all distinct, or mixed;
     - documents with the same used colours and masses but different bin counts are not grouped,
       and fitting on them is rejected with the calculator's message;
     - two fits on the same data rank identically;
     - `fit` logs one INFO event with `correlation_id`, `metric`, `training_documents` and
       `distinct_histograms`, checked through the record's `vars()`;
     - rewrite the 4 `hnswlib.Index`-patched tests (`:39-73`, `:104-111`) on a small real
       calculator;
     - drop `num_candidates` from the helpers `_core` (`:27`) and
       `_core_of_unequal_code_count_documents` (`:100`), keeping the tests at `:75`, `:80` and
       `:113` that use them.
   - `test_color_histogram_classifier.py` (14 patched tests):
     - delete the 6 index-construction tests (`:164`, `:175`, `:186`, `:194`, `:210` and
       `:386`: one row per document, cosine space, `ef=100`, `ef ≥ num_candidates`, single thread,
       fewer than `num_candidates`), and with them the `num_candidates` caller at `:404`;
     - rewrite the other 8 (`:136`, `:150`, `:226`, `:251`, `:279`, `:303`, `:325`, `:349`) to rank
       through a real calculator. Rename "two_phase_retrieval", "rerank_every_shortlisted" and
       `:326`'s "reranked_candidates" to what they now check;
     - add the selector-agreement test, parametrised over the three calculators:
       `ColorHistogramClassifier.predict` equals `ValidationAccuracyCheckpointSelector._predict_all`
       on the same encoded documents. `_predict_all` is private, but it is the selector's only
       per-document output; its public `__call__` returns only an accuracy.
   - `test_color_histogram_retriever.py`: rewrite the 5 `hnswlib.Index`-patched tests
     (`:107-160`) the same way.
   - `test_pipeline_integration.py:463-494`: drop `num_candidates`, and move both colour tests out
     of `TestRealHnswlib` into a class named for the colour index; the class's other three tests
     still exercise the dense `hnswlib` classifier. Rename the tests to what they check, e.g.
     `test_should_attach_each_colour_index_row_to_its_own_label_when_k_is_one` and
     `test_should_return_the_k_nearest_in_distance_order_when_k_is_below_the_training_size`
     (6 distinct histograms, k=4). The expected values are unchanged.
   - `test_synesthetic_architecture.py`, next to `:114-125`: an archrule that matches
     `color_histogram_retrieval_core`, `color_histogram_classifier` and
     `color_histogram_retriever` with `.should_not_import("hnswlib", "hnswlib.*")`. A probe in
     review showed it flags the lazy import at c05b7b6, so it is not vacuous.
   - Generated-sentence tests:
     - `test_eval_suite.py:187` (the filter that finds the ranking statement), `:569-587` (the JS
       and Wasserstein sentences), `:592` (the vote sentence, without "after re-ranking"),
       `:612` (the memory sentence), `:662-666` (the bin count, which only the shortlist
       sentence stated; it now expects "a dense 1,024-bin histogram" from the memory sentence);
     - `test_authorship.py:479` (the JS sentence), `:502` (the memory sentence), `:560-563` (the
       Wasserstein sentence);
     - new: one Sinkhorn wording test per CLI, `EvalSuiteArgs(distance="sinkhorn")` and
       `AuthorshipArgs(distance="sinkhorn")`, each expecting the sentence formatted from
       `SINKHORN_SHORTLIST_SIZE`;
     - new: a parametrised negative test in `test_eval_suite.py`, and new entries in
       `test_authorship.py:460-472`'s retired-prose list, for "shortlist", "re-rank",
       "approximate HNSW" and "ties keep their cosine order".
   - `evaluation/color_histogram_retrieval_core.py`:
     - remove the four parameters (`:16-36`) and the local `hnswlib` import in `fit` (`:39`);
     - `fit` encodes the samples as today but drops the float32 histogram matrix (`:52-54`),
       whose stacking would raise numpy's shape error on mixed bin counts before the calculator
       could. It groups identical histograms (keyed by bin count, used-colour indices and masses,
       the last two as bytes), sets `self.index =
       distance_calculator.index_references(distinct_documents)`, which raises the calculator's
       mismatch error, then sets `histogram_dim` from the first document's `num_bins`, and logs;
     - `rank` encodes the query, calls `self.index.nearest(query_doc, k)`, and expands groups
       (SPEC Decision 8);
     - `representation_bits_per_document` is unchanged.
   - `color_histogram_classifier.py:17-39`, `color_histogram_retriever.py:16-34`: drop the four
     parameters.
   - `ml/distance_calculator_factory.py`: re-export `SINKHORN_SHORTLIST_SIZE` with an explicit
     `as` alias, so ruff does not flag it as unused.
   - `interface/cli/eval_suite.py`:
     - `:79-85`, `:527-530`: SPEC Decision 13's three sentences. `_ranking_statement` takes k, so
       the Sinkhorn sentence states `max(k, SINKHORN_SHORTLIST_SIZE)`;
     - `:91-92`: the vote sentence without "after re-ranking";
     - `:154`: "Color evaluation keeps a dense {bins:,}-bin histogram per training document."
   - `interface/cli/authorship.py`: `:73-76` and `_colour_ranking` (`:396-399`) give the same
     three sentences for paragraphs; `:484` gives the memory sentence for paragraphs.

5. [ ] **Docs** (commit 5)
   - Make the README.MD, `docs/design.md` and `docs/cli.md` edits in SPEC Decision 13, except the
     numbers and the sweep timing, which commit 7 makes. That includes:
     - README `:21-22`, `:39-40`, `:73-74`, `:81-82`, `:88-89`, `:141`, `:222`, `:225`;
     - `docs/design.md:8-9`, `:223-224`, `:243`, `:296-297`, and `:275` rewritten to cover both
       paths: colour rows rank exactly with no index, the hnsw baseline's index is built seeded
       and single-threaded;
     - `docs/design.md`: one paragraph naming the bounds and the tie rule; `:315`'s future-work
       item removed; the ports table's `DistanceCalculator` row (`:44`) also names
       `NearestReferenceSearch` with the exhaustive default and the four prepared searches;
     - `docs/cli.md:153`, `:321-322`, `:515-516`.
   - `.specs/ROADMAP.md`: a 049 entry after 048's, recording the exact search and superseding the
     044 entry's cosine-shortlist disclosure.
   - `tests/colors_of_meaning/shared/test_docs_claims_consistency.py:523-537`: rename the class
     to `TestDocsDiscloseTheEvaluationRanking`.
     - Each of README.MD, design and cli must contain "distance tie goes to the earlier training
       document". None does today, so the check bites; "ranks every training document" is not
       used, because README already says it of the one-colour control.
     - A negative check rejects "shortlist", "re-rank", "approximate hnsw" and "ties keep their
       cosine order" in all three. The hnsw rows' "approximate cosine similarity (HNSW)" and the
       design doc's "seeded and single-threaded" hnsw sentence stay allowed.
     - The negative check runs on lowercased text. Doc text about Sinkhorn uses SPEC Decision
       13's max(k, 100) wording and names no class or constant containing "Shortlist".
     - The three tests that today require "shortlist" (`:530-537`) are replaced by the positive
       tests; the class's other two tests (`:524-528`) stay.
     - The guard reads README.MD and `docs/` only, so this spec's own text does not trip it.

6. [ ] **Spawn the sweep's workers** (commit 6, added during implementation; SPEC Decision 14)
   - Test first in `test_authorship_scaling_sweep.py`: `create_scaling_process_pool` passes a
     `spawn` multiprocessing context; it fails while the pool forks.
   - `create_scaling_process_pool` builds its `ProcessPoolExecutor` with
     `mp_context=multiprocessing.get_context(WORKER_START_METHOD)`, `WORKER_START_METHOD = "spawn"`.
     The submitted work was already pickled under `fork`.
   - The initializer, renamed `prepare_scaling_worker(parent_correlation_id)`, pins one torch
     thread, calls `configure_logging()` and binds the id the pool passes as
     `initargs=(current_correlation_id(),)`. Tests: the initializer and its `initargs`; a prepared
     worker writes "Completed scaling sweep training" as a JSON line under the parent's id; a
     real one-worker spawned pool returns the parent's id from `current_correlation_id`. That
     last test runs in a subprocess with a 120 s timeout, because leaving the pool's `with`
     block waits for its workers, so only a subprocess bounds a hung worker.

7. [ ] **Regenerate** (commit 7)
   - Before the full run (V4a): in the regeneration worktree, run the investigation's
     scratch-only `regeneration-routes/scripts/retrain_sweep_cap60.py --seeds 0` with
     `TORCH_THREADS=1`, its `--sentence-cache` and a scratch output directory, and compare the
     projector's and codebook's sha256 with `/vagrant/artifacts/scaling_sweep`. On a mismatch,
     stop and ask the owner.
   - In a worktree of commit 5's tree, with real copies of `artifacts/` and `documents/` and the
     CI tox shim, check free disk space, then run `./bin/generate --only eval-suite --only
     rate-distortion --only structure-objective --only documents-rate-distortion --only
     authorship --refresh-scaling --scaling-workers 4`.
   - Record each stage's wall time.
   - Diff against the committed reports:
     - under `reports/`, only SPEC Decision 12's files may change;
     - the control rows must be byte-identical with `eval_results.md`'s seconds column masked,
       and the ρ columns byte-identical;
     - every cell in SPEC's per-cell table must match its prediction to 4 decimal places (the
       cap-60 mean may print 0.1312 or 0.1313), or the difference is explained first.
   - Compare the sha256 of the 24 retrained `projector_{cap}_{seed}.pth` and codebooks with
     `/vagrant/artifacts/scaling_sweep`.
   - Update every README.MD and `docs/design.md` number quoted from these reports, and every
     figure derived from them:
     - README `:11-13` (one colour not distinguishable from the distribution);
     - README `:54`, `:60`, `:66` (colour rows);
     - README `:84-86` (gaps to the controls, TF-IDF and the full embedding);
     - README `:91-98` (MRR, recall, the IMDB floor and the "separates" claims; SPEC predicts
       20 Newsgroups recall@10 stops separating and recall@5 starts);
     - README `:101-107` (IMDB and 20 Newsgroups gaps, ratios and "not distinguishable");
     - README `:131`, `:239-240` (structure objective's 0.8138 and 0.7354);
     - README `:139-145` (authorship accuracy, its ratio to chance, "within the noise");
     - README `:147-154` (the 26.4-point gap, the 13.9-point split, the cap-300 average);
     - README `:158-160` (sweep means, +0.057, 1.45×, where most of the gain lies);
     - README `:170-176` (rate-distortion means, the JS peak, the seed-42 line);
     - README `:225`, `:231-232` ("not distinguishable", "trails TF-IDF and the full
       embedding");
     - `docs/design.md:197-198`, `:213-217`, `:287-289`;
     - README `:56`'s 81.57% is the `document_code` row and does not change.
   - Recompute every gap, ratio and margin from the regenerated report. Re-check each
     "not distinguishable", "separates" and "above"/"below" conclusion against the report's own
     margin (`docs/design.md:257`), and reword it when its direction changes. The commit message
     lists every changed conclusion.
   - Update the sweep timing: `bin/generate:528-531` quotes measured times with their worker
     counts; README `:482-484` keeps spec 038's projected 626 h → 7 h as spec 038's claim and adds
     this refresh's measured wall time at 4 workers.
   - Append "Verification of the implementation" to SPEC.md: gate counts, regression-on-main
     output, the V4a check, stage times, the diff summary, the projector comparison and the
     `eval` trap check (V5).

## Acceptance Criteria Coverage

| Criterion | Task | Evidence |
|---|---|---|
| Exact neighbours, every committed distance | 2, 3, 4 | the calculator and core property contracts |
| Regression tests | 4 | V1 (fail on c05b7b6), the gate (pass) |
| Earth-Mover pruning exact, bound property | 3 | the corner-palette bound property, the stop-count test |
| Sinkhorn approximation | 3, 4, 5 | the Sinkhorn search tests, the per-CLI Sinkhorn wording tests, docs |
| Identical histograms scored once | 4 | the grouping and mixed-bin tests |
| Deterministic | 4 | the two-fits test; no RNG or threads in the module |
| One rule with the selector | 4 | the selector-agreement test |
| Vote unchanged | 4 | the existing vote tests, kept |
| Parameters removed | 4 | the test run (test callers); mypy (`src` callers) |
| `hnswlib` out of the colour path | 4 | the archrule |
| The port can rank, empty inputs | 1, 2, 3 | the domain tests, the batch contract |
| Vectorised cosine matrix | 2 | the batch contract |
| Report wording, docs | 4, 5 | the wording and retired-phrase tests, the doc guard |
| Sweep workers spawned, with logging and the parent's correlation id | 6 | the start-method, initializer and real spawned-worker tests |
| Regenerated reports, conclusions, sweep projectors, timing | 7 | V4a, V4 |
| Gate | all | V2, V3 |

## Testing Strategy

- Every test follows the project rules: at most two checks per test, assertions only inside test
  functions, names starting `test_should_`, and more than bare mock calls.
- The property tests use the project's Hypothesis profile (`tests/conftest.py:12-21`,
  derandomised).
- The new property and unit tests stay small: the 8-colour grid, at most 40 documents and 6
  distinct histograms. The investigation measured each property test at 0.56–1.58 s. Three
  groups are larger, and V6 times them:
  - the three regression tests: 205 documents, up to about 205 distinct histograms, 0.02–0.16 s
    each;
  - the Sinkhorn boundary test: at least 101 one-hot references on the 512-colour grid, about
    0.2 ms per Sinkhorn solve;
  - the Jensen-Shannon bit-identity test: one block of more than `QUERY_CHUNK_SIZE` (512)
    queries.
- Real calculators replace `hnswlib` mocks wherever a ranking is checked, so the tests check
  observable rankings rather than calls.
- Verification steps:
  - **V1.** Run the three regression tests against c05b7b6's `src/` in a scratch worktree, and
    record 3 failures (not a collection error).
  - **V2.** Gate every commit tree with `gate.sh`: tox and shellcheck in a clean worktree.
  - **V3.** Run `bin/test` in the arm64 builder image on the final tree.
  - **V4a.** Retrain one sweep projector at one thread and compare its sha256 (task 7).
  - **V4.** Regenerate (task 7).
  - **V5.** Run `tox -e eval -- --config configs/base.yaml` (AG News, 12,000 training
    documents) once on the final tree. Accuracy must be about 0.82, against 0.4199 on c05b7b6;
    record the value.
  - **V6.** Time the pytest suite quietly back to back with c05b7b6, including the Sinkhorn
    tests, and report the difference.

## Observability Plan

- `ColorHistogramRetrievalCore.fit` logs one INFO event, "Indexed colour histograms for exact
  nearest-neighbour search". Its fields are `correlation_id` (from `current_correlation_id()`),
  `metric`, `training_documents` and `distinct_histograms`.
- No new metrics or tracing.

## Risks and Mitigations

- **Risk: a prepared Jensen-Shannon row is not bit-identical to the full matrix in some layout,
  so ties order differently from the selector.**
  → *Mitigation:* the design check found every row identical at 5,340, 12,000 and 25,000
  references. Task 2 pins bit-identity across chunk boundaries, and the selector-agreement test
  covers it end to end.
- **Risk: the Earth-Mover bound exceeds the computed distance by more than the tolerance on some
  palette.**
  → *Mitigation:* the analytic bound on `ot.dist`'s undershoot is about 7.9e-6 and the largest
  measurement 4.9e-6; the tolerance is 1e-4. The property test draws near-coincident colours at
  the Lab extremes. A violation would show as a property failure, not a silent prune.
- **Risk: the regenerated values miss the predictions.**
  → *Mitigation:* each prediction came from an independent trial script, and SPEC lists every
  cell. A mismatch stops commit 7 until it is explained.
- **Risk: `--refresh-scaling` produces projectors that differ from the cached ones.**
  → *Mitigation:* V4a checks one projector at one thread before the long run. The sha256
  comparison checks all 24. If they differ, the manifest reflects retraining as well as the
  search, and the verification section says so.
- **Risk: the regeneration takes 5–12 h and the disk is nearly full** (it was 97% during
  spec 048).
  → *Mitigation:* check free space before starting. Run the authorship stage at 4 workers.
  Delete the worktree and tox workdir after copying the outputs.
- **Risk: the vectorised cosine changes `train`'s cosine selection.**
  → *Mitigation:* no committed config trains with cosine. The values move by at most about
  1e-14, and SPEC's CLI Impact discloses it.
- **Risk: the bound code is hard to keep at xenon grade A.**
  → *Mitigation:* split it into small helpers (ragged supports, per-axis tables, relaxed bound,
  walk), as the prototype does. Run `tox` per task, not only per commit.
- **Risk: the pytest suite grows past its timing budget.**
  → *Mitigation:* 23 mocked tests go, the new ones are small, and the Sinkhorn tests use one-hot
  references. V6 measures the difference.
