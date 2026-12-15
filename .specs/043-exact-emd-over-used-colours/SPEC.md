# Feature: Exact Earth-Mover distance over the colours a document uses

## Overview

The colour pipeline compares documents by exact Earth-Mover distance (Wasserstein-1 over a
Euclidean Lab ground cost). Spec 019 judged that too slow to run at scale: "~92 ms per call"
made "a full test set hours of compute". In response the repository grew four things:

- a sliced-Wasserstein proxy (`SlicedWassersteinDistanceCalculator`), which became the default
  distance in `eval_suite`, `compare_objectives`, `compass`, `grounding` and `generate`;
- a fidelity gate that is supposed to fail the suite when the proxy changes the answer;
- sample caps sized to EMD's cost: the 400-sample AG News headline in the README and the
  200/400-sample `rate_distortion` sweep;
- an API whose `POST /query/palette` handler is `async def` but runs the same slow distance on
  the event loop.

The 2026-12-14 review found that the cost was self-inflicted, and this spec's investigation
confirmed and sharpened that:

1. **Exact EMD is slow only because of the bins a document does not use.**
   - `WassersteinDistanceCalculator` precomputes a 4,096 × 4,096 float64 cost matrix (134 MB) and
     hands `ot.emd2` the full 4,096-bin histograms (`wasserstein_distance_calculator.py:25,45,57`).
   - POT 0.9.7 already solves the linear program only over the non-zero bins. About 96% of each
     call's time is POT estimating dual potentials for the empty bins
     (`ot/lp/_network_simplex.py`, `estimate_dual_null_weights`), which builds a 4,096 × 4,096
     violation matrix. POT then inflates the transport plan back to 4,096 × 4,096
     (`_inflate_from_active_subset`). Each call therefore allocates about 269 MB, two 134 MB
     arrays, on top of the 134 MB the calculator keeps (VERIFIED).
   - Documents use few colours: an AG News document uses 2.1 codes on average, and 55% use a
     single colour. Solving over the used colours, with the ground cost built from those colours'
     Lab coordinates, gives the same distance to within 1.3e-13 on 4,500 real document pairs from
     AG News, IMDB and the authored corpus. It is 130–200× faster per call on real documents: about
     0.11 ms against 17–20 ms on a quiet VM (VERIFIED).
2. **The proxy is now slower than the distance it replaced.** Restricted exact EMD costs about
   0.11 ms per call on AG News, 0.14 ms on IMDB and 0.16–0.25 ms on 20 Newsgroups. The proxy costs
   0.5–1.7 ms on the same documents, 3–11× slower (VERIFIED). The proxy also measures a different
   quantity: POT's `sliced_wasserstein_distance` defaults to `p=2` and the calculator never sets
   `p`, so it computes SW₂, not W₁ (`sliced_wasserstein_distance_calculator.py:32-39`). The
   exact/proxy ratio varies widely (VERIFIED), so no constant rescale relates the two:
   - 1.04–1.73 on the committed compass and grounding inputs;
   - about 1.05–2.3 on real AG News and IMDB pairs;
   - about 2.4 on diffuse synthetic documents;
   - 0.8–1.06 on the locally saved book chapters, where exact is the smaller of the two.

   Spec 019 described the proxy as "a true lower-bound metric"; the last range shows that does
   not hold here.
3. **The gate's accuracy check was typed in.**
   - `eval_suite.py:94` defaults `--fidelity-accuracy-delta` to `0.0`, `:281` passes it through
     unchanged, and `bin/generate:316` passes `0.0`. README.MD:60 nevertheless reports "an accuracy
     delta of 0.0 points".
   - Measured for real, switching the three committed colour rows from the proxy to exact EMD
     moves accuracy by −0.18 points (AG News), −1.50 (IMDB) and +1.33 (20 Newsgroups) (VERIFIED).
     Two of these exceed the gate's own 1.0-point limit. All three are within one binomial
     standard error (about 0.6, 2.0 and 1.5 points). The honest statement is therefore "the deltas
     were never measured, and they are noise-level in both directions", not "0.0".
4. **The API blocks while it computes.** `query_by_palette` is `async def`
   (`interface/api/controller/query_controller.py:24`). It runs one full-palette EMD per corpus
   document on the event loop. On synthetic corpora on this VM that took 7–19 s at 400 documents and
   44–148 s at 2,000.
   During a 29.3 s query, `GET /health/live` waited 28.8 s (VERIFIED on a real uvicorn).
5. **A latent crash.** `ColoredDocument` accepts histograms whose mass is within about 1.1e-5 of 1
   (`colored_document.py:20`). POT's marginal check raises `AssertionError` when two masses differ
   by more than about 1.5e-6, so the current calculator crashes on document pairs the domain
   accepts (VERIFIED).

This spec computes exact EMD over the colours each document uses and stops storing a cost matrix.
It deletes the proxy and the gate, and recalibrates the two thresholds that were tuned on the
proxy's scale. It lifts the EMD-driven sample caps, makes the query handler synchronous, and
regenerates the five committed reports that depended on the proxy. It is the second fix in the
sequence the 2026-12-14 review recommended.

## User Stories

- As an evaluator, I want every colour-pipeline number in the README to come from the exact
  distance the design describes, so that I do not have to trust an approximation and a gate that
  never measured its accuracy half.
- As a researcher, I want exact EMD to be cheap enough to run on every evaluation, so that sample
  sizes are chosen for statistics rather than for distance cost.
- As an operator, I want `/health/live` to answer while a palette query is running, and a query to
  take milliseconds rather than tens of seconds, so that probes do not kill a healthy pod and the
  API is usable.
- As an operator, I want the API process to stop holding a 134 MB cost matrix it never needs.
- As a maintainer, I want one distance implementation instead of an exact one, a proxy, a gate
  and a rank-correlation port that exists only for the gate, so that there is less code to keep
  honest.

## Acceptance Criteria

### Exact distance over used colours

- [ ] Given two colour documents, when `WassersteinDistanceCalculator.compute_distance` runs,
  then `ot.emd2` receives only each document's non-zero bins. Its cost matrix has shape
  (used bins of the first, used bins of the second), never (codebook size, codebook size).
- [ ] Given a codebook, when the calculator is constructed, then it computes no cost matrix: it
  keeps only the palette's Lab coordinates (codebook size × 3). A spy on `ot.dist` sees no call
  during construction, against one 4,096 × 4,096 call today. The memory effect, 134 MB retained
  today against about 0.1 MB, is measured in end-to-end verification.
- [ ] Given random documents, when the restricted distance is compared with an inline reference
  that solves over the full palette, then they agree to within 1e-9. The documents are:
  - 1, 3, 30 and 300 sentences on a 512-colour uniform grid;
  - 30 and 300 sentences on a seeded, scattered (non-grid) 64-colour palette.

  No test builds a 134 MB matrix.
- [ ] Given two identical 300-sentence documents on a scattered palette, when their distance is
  computed, then it is exactly `0.0`. The ground cost between a colour and itself is zero by
  construction. Without that, `ot.dist` on two separate coordinate arrays leaves a residue of up
  to about 4e-6 on roughly one in eight diagonal entries of a scattered palette (none on the
  shipped 16³ grid), so identical documents could score slightly above zero. Both scattered
  tests fail on a mutant that skips the zeroing.
- [ ] Given two documents the domain accepts whose masses differ by more than 1.5e-6, when their
  distance is computed, then it returns a finite value instead of raising `AssertionError`. Each
  side's used mass is renormalised to 1 before the solve.
- [ ] Given `sinkhorn_reg > 0`, when a distance is computed, then the entropic solve also runs
  over the used colours only. On a small codebook it matches a full-support Sinkhorn reference
  once both have converged. The `np.errstate(divide="ignore")` workaround is removed if the
  restricted solve emits no warning under `-W error`.
- [ ] Given the benchmark workload (4,096-colour grid, single-colour and three-colour documents),
  when the restricted calculator is timed over at least ten pairs against the full-palette
  reference, then it is at least 20× faster. The measured margin is about 120–140× on a quiet VM
  and about 90× under tox's coverage tracing. The test is `benchmark`-marked, and tox runs those
  (`tox.ini:37` passes `-m ""`).
- [ ] Given the committed exact-EMD rows of `reports/rate_distortion.md` (12 bits: 0.8050), when
  they are recomputed with the restricted calculator at the committed 200-sample settings, then
  they reproduce exactly: 0.6483, 0.7217, 0.7883 and 0.8050 at 3, 6, 9 and 12 bits. This was
  VERIFIED during specification, and is re-checked after implementation.

### Proxy and gate removed

- [ ] The following are deleted together with their tests and their two pytest-archon rules:
  - `infrastructure/ml/sliced_wasserstein_distance_calculator.py`;
  - `domain/model/distance_fidelity.py`;
  - `application/use_case/evaluate_distance_fidelity_use_case.py`;
  - `domain/service/rank_correlation_calculator.py`;
  - `infrastructure/evaluation/spearman_rank_correlation_calculator.py`.

  The last two exist only for the gate (VERIFIED by grep). Each archon rule is deleted together
  with its module, because a `.match()` that selects nothing hard-fails pytest-archon. POT stays
  asserted as an infrastructure dependency through a rule on `wasserstein_distance_calculator`.
- [ ] Given `EvaluationSuiteUseCase`, when it runs, then `execute(cells)` takes no fidelity
  argument. `EvaluationCell` has no `requires_fidelity`, and `UnfaithfulProxyError` no longer
  exists.
- [ ] Given `eval_suite`, when its arguments are parsed, then these six options no longer exist:
  `--fidelity-dataset`, `--fidelity-samples`, `--fidelity-pairs`, `--fidelity-accuracy-delta`,
  `--threshold-spearman` and `--max-accuracy-delta`. The default `--distance` is `wasserstein`.
  The written report has no gate section, and its reproduce command has no `--fidelity` option.
  Its header names the distance actually used: exact Earth-Mover distance over used colours
  under `wasserstein`, and the metric's own name otherwise.
- [ ] Given the TF-IDF and HNSW rows of `reports/eval_results.md`, when the report is written,
  then their distance column reads `n/a`, because neither method uses a histogram distance. Today
  it prints the colour rows' distance.
- [ ] Given the distance choices, when the CLIs parse `--distance` or `--metric`, then no choice
  named after the proxy remains:
  - `eval`'s `DistanceChoice`, which `eval_suite` and `compare_objectives` reuse;
  - `rate_distortion`'s `RateDistortionDistance`;
  - the `metric` options of `compass`, `grounding` and `generate`.

  Defaults become `wasserstein` for `eval_suite` and `compare_objectives`, and `exact` for
  `compass`, `grounding` and `generate`. The same applies to the `CompassConfig.metric` and
  `GroundingConfig.metric` defaults in `shared/synesthetic_config.py`. Each CLI keeps its current
  name for the exact metric; unifying the names is a follow-up.
- [ ] Given `configs/agnews_full.yaml`, `configs/imdb_run.yaml` and `configs/newsgroups_run.yaml`,
  when they are read, then `distance.metric` is `wasserstein`.
- [ ] Given `bin/generate`, when it runs, then no stage passes a proxy distance or a fidelity
  option, and every committed reproduce command in `reports/` runs as written.
- [ ] Given the repository outside `.specs/`, when it is searched with the acceptance greps in
  PLAN.md, then no live reference to the proxy, the gate, its symbols or its retired cost claims
  remains. The only exception is the docs guard test that lists those terms.

### Thresholds measured under the proxy

- [ ] Given the committed narrative-compass demo (`outlines/sample_story.md`, structured
  projector), when it runs under exact EMD, then it flags exactly one beat, the off-key
  *Quarterly Earnings Review*. The demo threshold becomes `48.2`. That is the midpoint of the gap
  between the off-key beat's coherence (55.82) and the highest in-topic coherence (40.61). The
  committed 36.5 was set by hand to isolate the off-key beat. It sits close to the proxy-scale
  midpoint, 36.71, in a gap only 1.94 wide. This spec makes the midpoint rule explicit and applies
  it under exact EMD. At 36.5, exact EMD would flag beats 0, 1, 2 and 4 (VERIFIED). The rule is
  written into `docs/cli.md`.
- [ ] Given the committed grounding sample, when it runs under exact EMD at threshold 25, then
  the grounded answer still passes and the off-context answer is still flagged, at 13.35 and
  85.62 (VERIFIED), and README quotes those numbers.
- [ ] Given the CLI and config defaults of 25.0 for drift and grounding, when this spec lands,
  then they are unchanged. They were never calibrated (specs 023, 024 and 029 give no
  derivation), and `docs/cli.md` says so.

### Sample caps

- [ ] Given `rate_distortion`, when it runs with defaults, then `--max-samples` is 1000, not 400.
  `bin/generate` runs it at 1000 instead of 200. Spec 041's PLAN (`:146-149`) kept 200 explicitly
  because exact EMD cost "~92 ms per call".
- [ ] Given the README's "Reproducing the results" section, when it is read, then it no longer
  presents a separate 400-sample evaluation headline (81.25%, with TF-IDF 82.00% and HNSW 85.25%
  at 400). The evaluation numbers are the exact-distance table at the top, produced by
  `eval_suite`. `configs/agnews_run.yaml` keeps `dataset.max_samples: 400`. The README describes
  it as the training-set size of the shipped `projector.pth`, and also as the default sample cap
  of `eval` and `compare_objectives` when `--max-samples` or `--train-samples` is omitted.
  Changing it would retrain the shipped model and move every AG News number, including
  ρ −0.3904. The `docs/cli.md` example that evaluates with this config gains `--max-samples 4000`.
- [ ] Given the `eval_suite` budgets 4000/600/600, when this spec lands, then they are unchanged.
  Encoding now dominates every cell: an IMDB classification pass takes 279 s cold, of which the
  distance is 8 s (about 295 s and 16 s for the whole cell, including retrieval).
  Keeping them makes the regenerated table differ from the committed one only by the metric
  change. Raising IMDB and 20 Newsgroups to 4,000 is part of fix #3, which reworks this table.
- [ ] Given the colour classifier's 100-candidate cosine shortlist, when this spec lands, then it
  is unchanged. It predates exact EMD: c231593 on 2026-03-01, against 41e5f13 on 2026-06-21. On
  AG News, shortlist plus exact EMD scores 0.8176 against 0.8175 for exact EMD over every
  reference, across all 7,600 test queries (VERIFIED).

### API

- [ ] Given `POST /query/palette` is processing a query, when `GET /health/live` arrives, then it
  answers without waiting for the query. A deterministic in-process test holds the use case
  inside `execute` on an event and requires liveness to answer within 1 s. It fails on today's
  `async def`.
- [ ] Given the change from `async def` to `def`, when `build/openapi.json` is generated, then it
  is byte-identical: the function keeps the name `query_by_palette`, so `operationId` is
  unchanged.
- [ ] Given a synthetic 2,000-document corpus served by the API on the development VM, when a
  palette query is timed, then it answers in well under 1 s, against 44–148 s today. The corpus
  has 3 random codes per document, built with `ColoredDocument.from_color_sequence` over the
  4,096-colour grid with numpy `default_rng(0)`; it is the corpus the baseline was measured on. With a corpus present, steady-state RSS falls
  by about the 134 MB matrix. This is checked in end-to-end verification, not as a wall-clock
  test, because timings on a shared VM vary 3–4×.

### Reports and docs

- [ ] The five reports that depended on the proxy are regenerated by `./bin/generate` and
  committed:
  - `reports/eval_results.md`;
  - `reports/rate_distortion.md` and `reports/figures/rate_distortion.png`;
  - `reports/structure_objective.md` and `reports/figures/structure_objective.png`;
  - `reports/story_compass.md` and `reports/figures/story_compass.png`;
  - `reports/grounding_audit.md`.

  No other report is regenerated, because the others use Jensen-Shannon or no distance.
- [ ] Given the regenerated `reports/structure_objective.md`, when its pre-registered adoption
  verdict is read, then it matches the committed one. If it flips, implementation stops and the
  user decides: changing the shipped projector is out of scope.
- [ ] Given lock drift since the committed reports were generated, when the reports are
  regenerated, then every number that changes for a reason other than the metric is identified.
  These all moved: POT 0.9.7 → 0.9.7.post1, scikit-learn 1.9.0 → 1.9.1, matplotlib 3.11.1 →
  3.11.2, sentence-transformers 5.6.0 → 6.3.0 and transformers 5.14.1 → 5.25.1.
  - The pre-change `eval_suite` is run once under the current lock, and any difference from the
    committed report is attributed to the lock.
  - For `structure_objective.md`, the ρ columns do not depend on the histogram distance, so any
    change in them is lock drift. It is recorded, and the README's ρ figures are requoted if
    they move.
- [ ] `README.MD`, `docs/design.md`, `docs/cli.md`, `tox.ini` (the `eval_suite` description) and
  `.specs/ROADMAP.md` describe the exact distance over used colours. This includes every number
  quoted from the five regenerated reports. "Why a sliced proxy" in `docs/design.md` becomes an
  explanation of why exact transport is cheap. `docs/design.md` keeps the token `Wasserstein-1`
  that an existing guard requires.
- [ ] Given the README's book-generation paragraph, when it is read, then it no longer quotes the
  coherence range 5.6–18.2, which was measured under the proxy and cannot be re-run without
  `ANTHROPIC_API_KEY`. It keeps "zero regenerations and zero flags": re-scoring the saved chapters
  under exact EMD also gives no flag at 25 (VERIFIED, approximately: the saved files drop the
  model's chapter headings).
- [ ] Given `test_docs_claims_consistency.py`, when it runs, then a guard fails if README,
  `docs/cli.md` or `docs/design.md` mentions the retired proxy, the fidelity gate, a `--fidelity-`
  option, or the "~92 ms" or "~200×" cost claims. Following spec 040, the guard reads only those
  files, so it cannot match its own spec.
- [ ] Given `tox`, when it runs, then every gate passes with 100% branch coverage. Each new test
  has one assertion and a `test_should_…_when_…` name. Each new behavioural test fails on the
  pre-change code, except the named equivalence, zero-distance and Sinkhorn guards. Those pin
  behaviour the old code already had, and each kills a named mutant.

## Hexagonal Layer Impact

### Domain Layer (`src/colors_of_meaning/domain/`)

- Delete `model/distance_fidelity.py` and `service/rank_correlation_calculator.py`.
- The `DistanceCalculator` port is unchanged. `compute_distance_matrix` keeps its pairwise default
  for Wasserstein.

### Application Layer (`src/colors_of_meaning/application/`)

- Delete `use_case/evaluate_distance_fidelity_use_case.py`.
- `use_case/evaluation_suite_use_case.py`: remove `UnfaithfulProxyError`, `_unfaithful_reasons`,
  `_reject_unfaithful_scaled_cells` and `EvaluationCell.requires_fidelity`, and drop the
  `fidelity` parameter from `execute`.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

- `ml/wasserstein_distance_calculator.py`: restricted exact transport, renormalised used mass, a
  ground cost built per pair from the used colours' coordinates with same-colour entries set to
  zero, restricted Sinkhorn, and no stored matrix. The construction log reports `palette_coordinates_shape`
  instead of `cost_matrix_shape`.
- Delete `ml/sliced_wasserstein_distance_calculator.py` and
  `evaluation/spearman_rank_correlation_calculator.py`.

### Interface Layer (`src/colors_of_meaning/interface/`)

- `api/controller/query_controller.py`: `query_by_palette` becomes `def`.
- `cli/eval_suite.py`: remove the gate and its six options, default to `wasserstein`, and print
  `n/a` as the distance of non-colour rows.
- `cli/eval.py`, `cli/rate_distortion.py`: drop the proxy choice. `rate_distortion`'s
  `--max-samples` default becomes 1000.
- `cli/compare_objectives.py`: the default distance becomes `wasserstein`.
- `cli/compass.py`, `cli/grounding.py`, `cli/generate.py`: drop the proxy choice; the default
  metric becomes `exact`.

### Shared Layer (`src/colors_of_meaning/shared/`)

- `synesthetic_config.py`: the `CompassConfig.metric` and `GroundingConfig.metric` defaults
  become `exact`. `DistanceConfig.sinkhorn_reg` stays.

### Outside `src/`

- `bin/generate`: exact distances, no fidelity option, compass threshold 48.2, `rate_distortion`
  at 1000 samples.
- `configs/agnews_full.yaml`, `configs/imdb_run.yaml`, `configs/newsgroups_run.yaml`:
  `distance.metric: wasserstein`.
- `tox.ini`: the `eval_suite` description.
- `reports/`: the five regenerated reports and their figures.
- `README.MD`, `docs/design.md`, `docs/cli.md`, `.specs/ROADMAP.md`.

## API Contracts

No endpoint, request or response shape changes, and `build/openapi.json` is byte-identical.
`POST /query/palette` returns the same matches as before, with distances that agree to within
1e-13. Only candidates whose distances lie within 1e-13 of each other could swap places; none did
on the 400- and 2,000-document probes (VERIFIED). The handler now runs in FastAPI's threadpool
instead of on the event loop.

Known limits that this spec documents but does not change:
- Concurrent queries share AnyIO's worker threads but do not run in parallel. At real document
  sizes each solve is a few microseconds of GIL-bound Python and NumPy: over 2,000 three-colour
  documents, four concurrent queries took 1.74 s, against 0.21 s for one and about 0.85 s for four
  in sequence (VERIFIED). POT releases the GIL inside the solver, which pays off only on supports
  of hundreds of colours: four concurrent 300-colour queries took as long as one.
- With 40 or more queries in flight, AnyIO's default 40-token limiter can delay the `def`
  liveness handler, which shares the pool. At about 0.2 s per query on 2,000 documents, that
  needs a sustained load a trusted-network research service does not see.

## CLI Impact

Removed options. tyro exits 2 with "Invalid choice" or "Unrecognized options" if any is passed:
- `eval --distance sliced`;
- `eval_suite --distance sliced` and the six gate options;
- `rate_distortion --distance … sliced`;
- `compare_objectives --distance sliced`;
- `compass`, `grounding`, `generate --metric sliced`.

Changed defaults:
- `eval_suite --distance` and `compare_objectives --distance`: `wasserstein`.
- `compass`, `grounding`, `generate --metric`: `exact`.
- `rate_distortion --max-samples`: 1000.

A user who omits the flag silently gets exact EMD. Thresholds passed by hand to `compass`,
`grounding` or `generate` then change meaning, which is why `docs/cli.md` states the
recalibration rule.

## Dependency Injection

No new Lagom registrations. `interface/api/main.py` still registers `WassersteinDistanceCalculator`
through its factory. The factory is unchanged, and the object it builds is now about 0.1 MB.

## Observability

The calculator's construction log keeps its correlation id and replaces `cost_matrix_shape` with
`palette_coordinates_shape`. The suite no longer logs "Measured distance proxy fidelity against exact
transport". No new log lines.

## Evidence from the investigation

Gathered on 2026-12-15 on the development VM (8 cores, shared load), with the tox environment
from `uv.lock` (POT 0.9.7.post1, numpy 2.4.6). All results are VERIFIED unless marked.

| Measurement | Today | Used colours only |
|---|---|---|
| Exact EMD per call, real AG / IMDB / authored-corpus documents (quiet VM) | 17–20 ms | 0.11 / 0.14 / ~0.2 ms |
| Exact EMD per call, synthetic documents under heavy shared load | 87–130 ms | — |
| Restricted exact EMD per call, real 20 Newsgroups documents | not measured | 0.16–0.25 ms |
| Proxy per call, real AG / IMDB / 20NG documents | 0.5–1.7 ms | (deleted) |
| Exact EMD, synthetic 300-sentence documents | 24–28 ms quiet, 131 ms loaded | 4.2–5.3 ms |
| Largest difference from today's exact value | — | 1.3e-13 over 4,500 real pairs; bit-identical on 1–3-colour supports |
| Calculator construction / retained memory | 0.49 s / 134 MB | 0.009 s / 0.1 MB |
| API RSS with a synthetic 2,000-document corpus (steady / peak) | 598 / 742 MB | 469 / 469 MB |
| `/query/palette`, synthetic 400 / 2,000 documents | 7–19 s / 44–148 s | ~45 ms / ~0.2 s |
| `/health/live` during a 29.3 s query | waits 28.8 s | 1–2 ms (`def` handler) |

- **Cost depends on support size.** With 400 used colours per side, restricted EMD takes about
  10 ms; with 2,000, about 0.55 s.
  - No committed evaluation comes close. The largest support in a committed cell is 162 colours,
    in 20 Newsgroups, where restricted EMD costs a few milliseconds.
  - At full support, about 4,096 colours per side, it is roughly 10–40% slower than today,
    because the ground cost is built per call. The API's uniform fallback for an empty palette is
    the only such input, and the request DTO makes it unreachable.
- **Ground-cost source.** Three ways of building the restricted cost were compared:
  - Slicing a stored matrix reproduces today's values but keeps the 134 MB matrix.
  - `scipy` `cdist` on the used coordinates is exactly symmetric. It shifts near-tied distances by
    about 1e-13, which changed 1 of 100 kNN predictions against today's calculator (the accuracy
    on 1,000 queries was unchanged).
  - `ot.dist` on the used coordinates, with same-colour entries set to zero, gives the same
    entries as today's matrix. On random pairs it was bit-identical in 98 of 100 on the grid and
    100 of 100 on a scattered palette, with the rest within 3e-14. It gave 0 ranking changes on
    2,500 AG-like pairs.

  The last option is chosen. It changes no number that today's exact path produces, so every
  change in a regenerated report traces to the proxy's removal.
- **Measured proxy-to-exact deltas** on the committed `eval_results.md` colour rows:

  | Row | Proxy (committed) | Exact |
  |---|---|---|
  | AG News, 4,000 | 0.8175 | 0.8157 |
  | IMDB, 600 | 0.5483 | 0.5333 |
  | 20 Newsgroups, 600 | 0.1650 | 0.1783 |

  - The IMDB and 20 Newsgroups proxy rows reproduce exactly under the current lock.
  - The AG News proxy re-run hit a 590 s probe timeout, so it is re-run in PLAN task 0.
  - In `rate_distortion.md`, the 12-bit exact row (0.8050) sits 1.67 points above the proxy row
    (0.7883).
- **Compass under exact EMD.** Coherence is 37.98, 37.28, 40.61, 34.06, **55.82**, 21.49 and 34.85
  for beats 0–6. The off-key beat stays the maximum, with a margin of 15.21 instead of 1.94.
  - Lightness, chroma and hue do not depend on the distance, so README's "hue 16°" and "lowest
    lightness" claims stand.
  - A relative rule, the median plus three scaled MADs, isolates beat 4 under exact EMD and
    flags nothing under the proxy. It is recorded as a follow-up.
- **Regeneration cost.** The five affected stages take an estimated 4–6 h today, depending on VM
  load, and about 2.5–3.5 h after the change (INFERRED from the per-call costs). Of that, `structure-objective`
  retrains every arm, at about 1.6–2.3 h. `rate-distortion` at 1,000 samples takes about
  35–40 min, dominated by re-embedding.
- **Not covered by CI.** CI runs `tox`, ansible-lint, shellcheck and the image smoke test. It never
  runs `bin/generate` or the README commands, so report regeneration is verified on the
  development VM only. That is unchanged from every earlier report spec.

## Verification of the implementation

The implementation was verified on the development VM on 2026-12-15, with the tox environment
from `uv.lock`:

- **Task 0 baseline.** Before any change, `./bin/generate --only eval-suite` reproduced every value
  in the committed `eval_results.md`, including the AG News proxy row. Only the seconds column and
  the `POT 0.9.7.post1` provenance differed, so no report change below comes from lock drift.
- **Tests first.** Task 1's calculator tests ran 6 failed and 14 passed on the previous
  calculator; the four equivalence guards among the passes are meant to pass there, because they
  pin today's values. Dropping the same-colour zeroing fails both scattered-palette guards and the
  512-colour grid guard. Task 2's liveness test failed on
  `async def` in 5 of 5 runs and passes with `def`; `build/openapi.json` is byte-identical. Task 4
  turned 8 tests of the new defaults red, and removing the `ot` import from the calculator fails
  the re-pointed architecture rule. Task 6's three README and docs guards failed on the old docs.
- **Gate after every task.** Full `tox` from a fresh environment and a clean tree, with
  `artifacts/` and `documents/` absent as in CI, passed after each task, at 100% coverage with
  every static gate green: 2,082, 2,083, 2,051, 2,043, 2,043 and 2,046 passed, 4 skipped, against
  2,077 before. With `artifacts/` and `documents/` present, all 2,050 pass and none skip.
- **Same values.** On 4,500 real document pairs, 1,500 each from AG News, IMDB and the authored
  corpus, the restricted calculator matches the previous one to within 8.5e-14. It is
  bit-identical on every pair of single-colour documents (462 in that sample, and 1,500 more over
  351 distinct AG News codes), and on 84 of 100 pairs over a learned codebook.
- **Cost per call**, 60 random pairs per row, against the previous calculator on the same pairs
  under shared load. Construction falls from 413 ms to 1.6 ms.

  | Documents | Mean colours used | Before | Now | Largest difference |
  |---|---|---|---|---|
  | AG News | 1.9 | 52.7 ms | 0.11 ms | 3e-14 |
  | IMDB | 12.3 | 20.9 ms | 0.14 ms | 5e-14 |
  | Authored corpus | 5.5 | 19.6 ms | 0.14 ms | 3e-14 |
  | Synthetic, 50 colours | 50 | 24.6 ms | 0.23 ms | 0 |
  | Synthetic, 162 colours | 162 | 29.1 ms | 1.3 ms | 4e-14 |

- **API.** A real `uvicorn` served the synthetic 2,000-document corpus. A one-colour and a
  five-colour palette query answered in 0.23 and 0.24 s (medians of 5), against 44–148 s before.
  With two query loops running, 30 `GET /health/live` probes answered in a median of 6.1 ms and
  at most 19.9 ms. RSS was 475 MB at rest and peaked at 477 MB, against 598 / 742 MB before.
- **Reports.** `bin/generate` regenerated the five affected reports in two worktrees running side
  by side: `eval-suite`, `rate-distortion`, `compass` and `grounding` in 85 min, and
  `structure-objective` in 117 min, 3.4 h of stage time in all. `rate-distortion` took 45 min.
  - The colour rows match the exact column of the evidence table: 0.8157, 0.5333 and 0.1783.
  - `structure_objective.md`: every ρ and the verdict are unchanged. Only accuracies moved, which
    are now ranked by exact EMD: the shipped projector 0.8106 → 0.8138, `margin_ranking`
    0.7351 → 0.7354, `cosine_centred` 0.6296 → 0.6303.
  - `rate_distortion.md` at 1,000 samples: exact EMD still peaks at 12 bits, but only just
    (0.7970 against 0.7967 at 9 bits, inside the seed spread), and Jensen-Shannon still peaks at 9
    bits (0.7777, 0.7313 at 12). README and `docs/design.md` now say the exact curve is level from
    9 to 12 bits.
  - The compass flags only beat 4, at coherence 55.82 against the 48.2 threshold. Grounding keeps
    both verdicts, at 13.35 and 85.62 against 25.
  - Re-run from the README's commands, `story_compass.md`, its figure and `grounding_audit.md`
    came back byte-identical. The committed 200-sample `rate_distortion` settings reproduce the four
    exact rows of the previous report to the last digit (0.6483, 0.7217, 0.7883, 0.8050, and their
    standard deviations).
- **Acceptance greps.** Every grep in the PLAN prints nothing outside `.specs/`, the docs guard test
  and the unrelated pillow codec test.
- **Review.** A fact-check of 166 figures in README.MD, `docs/design.md` and `docs/cli.md` against
  the regenerated reports found four minor defects:
  - the README did not say that the rate–distortion figure plots only the first sweep
    (Jensen-Shannon, seed 42);
  - the `compare_objectives` example omitted `--config configs/agnews_run.yaml`, so it trained on
    12,000 samples instead of 400 and overwrote the committed report;
  - the `rate_distortion` example ran one distance and overwrote the committed report;
  - the `eval_suite` header's "exact" wording ignores `distance.sinkhorn_reg`.

  The first three were fixed. The fourth is recorded under the Sinkhorn follow-up below. The
  report header was also changed to the American spelling every other report uses.
- **Commit messages.** A second fact-check, of the commit messages and the pull request text,
  found that the spec's earlier claim that concurrent queries run in parallel held only for
  supports of hundreds of colours. The API Contracts section above now gives the measured
  behaviour.
- **Not yet verified.** The GitHub Actions run on the pushed branch.

## Out of Scope (recorded follow-ups)

- Removing the Sinkhorn option (`eval --distance sinkhorn`, `distance.sinkhorn_reg`). It is about
  1,000× slower than exact EMD even when restricted, it is biased, and nothing committed uses it.
  Removing it touches the strict config schema (`DistanceConfig.sinkhorn_reg`) and four YAML
  files: `agnews_full`, `agnews_run`, `imdb_run` and `newsgroups_run`.
  Until then, `eval_suite`'s report header says "exact Earth-Mover distance" for
  `--distance wasserstein` even under a config that sets `distance.sinkhorn_reg`, where `eval`'s
  factory builds the entropic solve. Every committed config sets it to `null`, so no committed
  report is affected; removing Sinkhorn removes the ambiguity.
- An exact search over every reference instead of the 100-candidate cosine shortlist. A
  centroid lower bound matched brute force on 1,000 AG News queries at shortlist speed, but was
  not measured on long documents. The README's "rather than by cosine similarity" wording belongs
  to fix #3.
- A closed form for single-colour documents (about 2× on AG News) and support caching in
  `compute_distance_matrix` (about 20%).
- Raising the IMDB and 20 Newsgroups `eval_suite` budgets, and adding control rows and chance
  floors (fix #3).
- Unifying the exact metric's name (`exact` in compass, grounding and generate; `wasserstein`
  elsewhere) and the seven duplicated distance factories (fix #7). This includes `compare.py` and
  the API treating every metric except `wasserstein` as Jensen-Shannon.
- `CompassConfig` and `GroundingConfig` are never read by any CLI.
- A relative drift rule instead of absolute thresholds.
- API input hardening: a weight of `Infinity`, a NaN, or two weights of 1e308 each return 500.
  `allow_inf_nan=False` alone does not fix it, because the 422 body echoes the value.
- Readiness disagreeing with the query route, and a liveness check that cannot fail (review
  finding 4).
- The API's brute-force scan of the whole corpus for large corpora.
- A lower bound on `pot` in `pyproject.toml`. Only `uv.lock` pins it.
- `eval_suite` fitting the colour classifier twice per cell. An embedding cache would roughly halve
  the stage.
- `projector.pth` is evaluated as `supervised` in one README command and `unconstrained` in
  `eval_suite`.
- The historical specs 001, 019, 023, 026, 029 and 041 keep their cost claims. Following spec 040,
  specs are records, and this spec supersedes them on the record.

## Decisions

The user approved this spec on 2026-12-15 with every recommendation below, including the
`.claude/` edits in item 5.

1. **The ground-cost source: `ot.dist` on the used colours with zero same-colour cost
   (approved).** It changes none of today's exact numbers. `cdist` is the numerically cleaner
   alternative, but it reorders near-ties and blurs the attribution of report changes.
2. **Restrict Sinkhorn now and remove it later (approved).** The alternative is to delete it
   in this spec, at the cost of a config-schema change unrelated to the proxy.
3. **Keep the `eval_suite` budgets at 4000/600/600 (approved).** Raising them here would move
   every TF-IDF and HNSW row as well, and fix #3 restructures the same table.
4. **Retire the 400-sample evaluation headline but keep the 400-sample training pin
   (approved).** Re-evaluating the headline at 4,000 would duplicate the table's AG News colour
   row, under a different mapper-type flag.
5. **Update the async controller example in `.claude/CLAUDE.md` (approved).** The
   example at `.claude/CLAUDE.md:264` presents `async def query_by_palette` as the pattern to
   follow. So does the scaffolder reference at
   `.claude/skills/hexagonal-architecture-scaffolder/references/existing-feature-example.md:99,117`,
   which also names the deleted proxy class. After this spec, both teach the pattern it removes.
   `.claude/` is outside every gate. These are the user's instruction files, so they change only
   with the user's approval, which was given.
6. **Implementation starts after PR #24 merges (approved).** The ROADMAP paragraph goes
   directly after 042's, and the README's Service image text sits next to the query-route
   sentences. Branch `043-exact-emd-over-used-colours` from the merged `main`.
