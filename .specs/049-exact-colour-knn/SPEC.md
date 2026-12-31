# Feature: Exact colour-histogram k-NN in evaluation

## Overview

Every colour-histogram classification and retrieval row is ranked by
`ColorHistogramRetrievalCore`. It builds an `hnswlib` cosine index over the dense 4,096-bin
histograms, takes the 100 approximate cosine nearest neighbours of each query as a shortlist,
and re-ranks only that shortlist by the configured distance
(`infrastructure/evaluation/color_histogram_retrieval_core.py:38-99`, at c05b7b6). The shortlist
dates from c231593 (2026-03-01), when one Earth-Mover distance cost about 92 ms. Since spec 043
it costs about 0.1 ms, and the shortlist now causes a measured failure.

**The failure.** On AG News at 12,000 training documents (the default `eval` run on
`configs/base.yaml`), the colour classifier scores 0.4199 against 0.8207 for an exact search
under the same distance. The investigation traced the cause through `hnswlib` 0.8.0's source:

- **The entry point depends only on the index size.** The index is seeded (`random_seed=100`,
  `M=16`), so each insertion's level comes from a fixed draw that ignores the data. The first
  insertion positions with level 1, 2, 3 and 4 are 11, 115, 4,373 and 81,624, so every index of
  4,374 to 81,624 documents enters the graph at the 4,374th training document. This was measured
  on libstdc++ (aarch64 Linux, the CI image's platform). libc++ uses another random engine, so
  macOS builds draw differently; that was not measured.
- **Identical histograms can form closed islands.** The neighbour-selection heuristic drops a
  candidate only when it is strictly closer to an already chosen neighbour, so identical copies
  never prune each other. More than 32 copies (the level-0 link limit) can form an island whose
  links point inward. At AG News 12,000 every node the search evaluated (132) was in the island;
  in a dense stress test, 18 of 347 copies kept outward links. The `hnswlib` maintainer describes
  the effect in hnswlib #263.
- **Disjoint histograms sit on a plateau.** Two histograms that share no colour are at cosine
  distance exactly 1.0. The search moves only to strictly closer nodes, so from a plateau it never
  leaves the entry point's neighbourhood.
- **The result.** On AG News at 12,000 the entry point lies in a group of 347 identical Sports
  histograms, and 5,552 of 7,600 queries (73%) get no colour-sharing candidate. At 25,000
  documents the entry point lies in a 165-copy group of mixed labels; the largest identical group,
  694 copies of the 12,000-document island's histogram, is elsewhere. There 95 of the first 2,000
  queries get no colour-sharing candidate, and accuracy over those first 2,000 of 7,600 queries is
  0.782 against 0.819.

**The shortlist is approximate at every size, not only above 4,373 documents.** Only the collapse
needs a large index:

- **HNSW misses colour-sharing neighbours.** At 1,000 documents (the committed `rate_distortion`
  budget) on the 4,096-colour grid, 17 to 20 queries per seed get no colour-sharing candidate
  although one exists (2 to 3 at 512 colours, none at 8 or 64). At 300 documents and 8 colours
  (`documents_rate_distortion`'s 3-bit point), HNSW agrees with exact k-NN on 62% of
  Jensen-Shannon predictions. Of the 113 changed predictions, 107 come from the order of
  equal-distance neighbours (the largest identical group has 108 members), and 6 from a strictly
  closer neighbour HNSW missed (on 11 of 300 queries).
- **A cosine shortlist is the wrong pre-filter for Earth-Mover distance.** Two documents that
  share no colour can still be close under it. Even an exact cosine top 100 misses a strictly
  closer Earth-Mover top-5 neighbour on 43% of AG News, 96% of IMDB and 87% of 20 Newsgroups
  queries at the committed 4,000 budget.
- **A plateau can crash the index.** On a pure one-hot plateau of 4,374 documents the current core
  raises `RuntimeError: Cannot return the results in a contiguous 2D array`.

**Evaluation disagrees with the checkpoint selector.** The selector that picks the documents
projector and the 24 scaling-sweep projectors ranks all training documents exactly
(`validation_accuracy_checkpoint_selector.py:48-61`: `compute_distance_matrix`, then a stable
argsort). The other shipped projectors are selected on structure (Spearman ρ), which ranks no
documents. The corpus-search commands and the API rank the whole corpus by the scalar distance
(`compare_documents_use_case.py:30-44`). Only evaluation uses the HNSW shortlist, so the
documents projector is selected under one ranking rule and reported under another.
`docs/design.md:315` already lists "exhaustive exact Earth-Mover search without the cosine
shortlist" as future work.

**This spec makes evaluation exact.** The core ranks every training document by the configured
distance. A tie (an equal `compute_distance_matrix` value) goes to the earlier training document,
which is the selector's rule; near-equal values keep the order their computed values give.
Exactness comes from the metric rather than from a smaller candidate set:

- **Earth-Mover** skips references whose provable lower bound already exceeds the current k-th
  distance.
- **Jensen-Shannon and cosine** are computed against every reference in one vectorised pass over
  a batch prepared once.
- **Sinkhorn**, whose computed values no Earth-Mover bound can bound from below, ranks only the
  training documents whose histograms are among the `max(k, 100)` nearest distinct histograms by
  exact Earth-Mover distance, and is documented as approximate.

`hnswlib` leaves the colour path. It stays as the dependency of the full-embedding `hnsw`
baseline, which the investigation measured and leaves alone.

The fix is justified by correctness, determinism and honest claims, not by accuracy:

- On `eval_results.md`'s three colour rows every accuracy change the trials measured is within
  noise (McNemar p ≥ 0.42, one seed).
- Elsewhere one arm moves far: `structure_objective.md`'s cosine_centred loses 11 points on seed
  43 through the tie rule (Decision 2), its mean accuracy goes 0.6303 → 0.6079, and its recall@5
  rises 7.6 points.
- Accuracy cells that go down: IMDB 0.5395 → 0.5343; 20 Newsgroups 0.1953 → 0.1918;
  `rate_distortion.md`'s 6-bit means (Jensen-Shannon 0.7177 → 0.7147, Wasserstein
  0.7243 → 0.7200) and its seed-42 Jensen-Shannon cells at 6 and 12 bits (0.7380 → 0.7360,
  0.7480 → 0.7310); `documents_rate_distortion.md` at 12 bits (0.0900 → 0.0867); cosine_centred
  0.6303 → 0.6079. The per-cell predictions are in Evidence.
- One README retrieval conclusion is predicted to flip each way (Evidence).

## User Stories

- As an evaluator reading `reports/`, I want each colour row to rank its training documents
  exactly by the distance the report names, so that the numbers measure the representation and
  not an index artefact.
- As a researcher running `eval` on the default config, I want the colour classifier to score
  what the histograms support (about 0.82 on AG News at 12,000 documents), not 0.42.
- As the project owner, I want evaluation and the checkpoint selector to rank by the same
  `compute_distance_matrix` values and tie rule, and corpus search to apply that rule to its
  scalar distance, so that a projector is reported under the rule it was selected by.
- As a maintainer, I want the colour evaluation to be deterministic without a seeded random
  graph, single-thread pinning or a platform-dependent level draw.

## Acceptance Criteria

### Exact ranking

- [ ] **Exact neighbours.** Given a fitted colour classifier or retriever, when it ranks a query
  for `k ≥ 1`, then it returns `min(k, N)` training documents with their distances. They are the
  first `min(k, N)` entries of all N training documents sorted by (distance, training index),
  where the distance is the calculator's `compute_distance_matrix([query], training)` value.
  A tie means an equal value; near-equal values keep the order their computed values give.
  `k ≤ 0` returns an empty list, as today.
- [ ] **Exact for every committed distance.** This holds for Wasserstein (exact Earth-Mover),
  Jensen-Shannon and cosine. A Hypothesis property test checks it on corpora with frequent
  duplicates and ties, k from −1 to N + 2, and all three distances.
- [ ] **Regression tests.** Tests that fail on c05b7b6 and pass after the fix cover:
  - an island of 200 identical histograms after 5 single-colour documents (Wasserstein);
  - an island of 200 *distinct* near-duplicate histograms, which collapsing duplicates alone does
    not cure;
  - a Jensen-Shannon `k=3` vote that the island currently outvotes.
- [ ] **Earth-Mover pruning is exact.** Once k references are held, the Earth-Mover search stops
  at the first reference in ascending (bound, index) order whose lower bound exceeds the k-th
  distance plus `BOUND_TOLERANCE` (Decision 7). A property test checks that the lower bound never
  exceeds the computed distance by more than the tolerance. Its palettes include near-coincident
  colour pairs at the Lab extremes, such as near (100, ±127, ±127), 2e-6 to 8e-6 apart.
- [ ] **Sinkhorn is a documented approximation.** Under `sinkhorn`, the search takes the training
  documents whose histograms are among the `max(k, 100)` nearest distinct histograms by exact
  Earth-Mover distance, and ranks them by Sinkhorn distance, ties to the lower training index.
  With at most 100 distinct training histograms this equals the exhaustive Sinkhorn ranking, and
  a test checks that case. `docs/cli.md` names the approximation where it describes the colour
  row (`:321-322`) and in the distance table's `sinkhorn` row (`:153`).
- [ ] **Identical histograms are scored once.** The core groups training documents with identical
  histograms (the same bin count, used colours and masses) and searches the distinct ones. It then
  expands the result back to training documents, so the result equals the ungrouped exact
  ranking.
- [ ] **Deterministic.** The colour core uses no random number generator, thread pool or
  platform-dependent structure. Two fits on the same data return identical rankings.
- [ ] **One rule with the checkpoint selector.** A test shows that, on the same training and
  query documents, `ColorHistogramClassifier` predicts the same labels as
  `ValidationAccuracyCheckpointSelector`'s ranking and vote. Each of the three distances is
  checked.
- [ ] **The vote is unchanged.** The majority vote over the k nearest, with a label tie going to
  the label met first, is unchanged.

### Interfaces

- [ ] **Constructor parameters removed.** `ColorHistogramRetrievalCore`,
  `ColorHistogramClassifier` and `ColorHistogramRetriever` no longer accept `num_candidates`,
  `M`, `ef_construction` or `ef`. No production caller passes them; the test callers are listed
  in Decision 9.
- [ ] **`hnswlib` leaves the colour path.** The three colour-histogram modules no longer import
  it, and an architecture rule keeps it out. `hnsw_classifier.py` and `embedding_retriever.py`
  keep it, and `pyproject.toml` keeps the dependency.
- [ ] **The distance port can rank.** `DistanceCalculator` gains `index_references(references)`,
  which returns a `NearestReferenceSearch` with `nearest(query, k)`. By default it ranks
  exhaustively through `compute_distance_matrix`, so a calculator without its own search is
  still exact. The three calculators override it (Decision 5). Every search returns `[]` for
  `k ≤ 0`.
- [ ] **Empty inputs.** For every calculator, `compute_distance_matrix` with no queries or no
  references returns an empty `(m, n)` array, and `index_references([])` returns a search whose
  `nearest` returns `[]`. A query or reference with another bin count is rejected with the
  existing message.
- [ ] **A vectorised cosine matrix.** `CosineHistogramDistanceCalculator.compute_distance_matrix`
  computes from sparse histograms in one pass and agrees with per-pair `compute_distance` within
  `rtol=1e-9, atol=1e-12`. This is the existing batch contract,
  `test_distance_calculator_batch_contract.py`.

### Reports, docs and regeneration

- [ ] **Report wording.** The generated sentences in `eval_suite.py` and `authorship.py` say what
  each distance does (Decision 13):
  - Earth-Mover: every training document, ranked "by exact Earth-Mover distance over the colors
    each document uses";
  - Jensen-Shannon and cosine: every training document, ranked by the distance "between the
    smoothed histograms";
  - Sinkhorn: only the documents among the exact Earth-Mover nearest `max(k, 100)` distinct
    histograms, called approximate;
  - every distance: "a distance tie goes to the earlier training document" (`authorship.py`
    says "paragraph" for "document" and "colours" for "colors").

  The vote sentence drops "after re-ranking", and the memory sentence says what evaluation keeps.
  The tests that pin the old sentences are updated, each CLI gets a Sinkhorn wording test, and a
  negative test keeps the retired phrases out of both generated reports.
- [ ] **Docs.** README.MD, `docs/design.md` and `docs/cli.md` describe exact colour k-NN and its
  tie rule (Decision 13). The doc guard at `test_docs_claims_consistency.py:523-537` requires
  "distance tie goes to the earlier training document" in each of the three, a phrase none of
  them carries today. A negative check rejects "shortlist", "re-rank", "approximate hnsw" and
  "ties keep their cosine order" in the lowercased text of all three, and replaces the three
  tests that today require "shortlist". The hnsw rows' "approximate cosine similarity
  (HNSW)" and design.md's determinism sentence for the hnsw baseline stay allowed.
  `.specs/ROADMAP.md` gains a 049 entry, and design.md's ports table names the new search port.
- [ ] **Regenerated reports.** The five `bin/generate` stages that use the colour core are
  re-run, the authorship stage with `--refresh-scaling`:
  - under `reports/`, only the files in Decision 12 change;
  - the `tfidf`, `hnsw`, `document_color`, `document_code` and chance rows stay byte-identical
    in every column except `eval_results.md`'s seconds column, which is compared masked;
    `structure_objective.md`'s ρ columns stay byte-identical;
  - every cell in Evidence's per-cell table matches its prediction to 4 decimal places (the
    cap-60 sweep mean is exactly 0.13125 in counts, so 0.1312 or 0.1313 both match), or the
    difference is explained in the verification section before committing.
- [ ] **README conclusions re-checked.** Every README.MD and design-doc figure derived from a colour
  row is recomputed from the regenerated reports: the gaps to the controls, TF-IDF and the full
  embedding; the multiples of chance; the "separates" and "not distinguishable" claims against
  their margins (`docs/design.md:257`'s rule). The two predicted flips are confirmed or refuted.
  A conclusion whose direction changes is reworded, and the commit lists it.
- [ ] **Sweep projectors.** The 24 projectors retrained by `--refresh-scaling` are compared by
  sha256 with the cached ones, and the comparison is recorded. The trials found 2 of 2
  byte-identical.
- [ ] **Measured sweep timing.** `bin/generate:528-531` quotes only measured sweep times, each
  with its worker count. README.MD:482-484 keeps spec 038's projection as its own claim and adds
  this refresh's measured wall time with its worker count.

### Gate

- [ ] **Gate.** Plain `tox` passes with 100% coverage on every commit, along with `shellcheck`. The
  final tree passes `bin/test` in the arm64 builder image with `artifacts/` and `documents/`
  absent.

## Hexagonal Layer Impact

### Domain Layer (`src/colors_of_meaning/domain/`)

- `service/distance_calculator.py` (edit) gains:
  - the `RankedReferences` alias;
  - a pure function `nearest_by_distance_then_index`;
  - the abstract `NearestReferenceSearch`;
  - `ExhaustiveNearestReferenceSearch`;
  - a concrete `DistanceCalculator.index_references`.
- All of it is numpy-only and side-effect free, and the domain imports nothing new.

### Application Layer (`src/colors_of_meaning/application/`)

- No change.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

- `ml/wasserstein_distance_calculator.py`:
  - `distance_between_supports`, which `compute_distance` delegates to;
  - the exact `LowerBoundedEarthMoverSearch`, bounded by the axis marginals and the relaxed
    Earth-Mover distance;
  - `SinkhornShortlistSearch` and `SINKHORN_SHORTLIST_SIZE`;
  - the `index_references` override.
- `ml/jensen_shannon_distance_calculator.py`: `PreparedJensenShannonSearch` (an exhaustive search
  against a `SmoothedHistogramBatch` built once) and the `index_references` override.
- `ml/cosine_histogram_distance_calculator.py`:
  - a prepared sparse form of the references;
  - a vectorised `compute_distance_matrix`;
  - `PreparedCosineSearch`, whose distances come from the same function as the matrix rows;
  - the `index_references` override.
- `ml/distance_calculator_factory.py`: re-exports `SINKHORN_SHORTLIST_SIZE`, so the interface
  layer can state the shortlist size without importing the concrete calculator (an architecture
  test forbids that import).
- `evaluation/color_histogram_retrieval_core.py`: no `hnswlib`; groups identical histograms;
  searches through `distance_calculator.index_references`; expands groups back to training
  indices; logs the fit.
- `evaluation/color_histogram_classifier.py`, `evaluation/color_histogram_retriever.py`: drop
  the four parameters.

### Interface Layer (`src/colors_of_meaning/interface/`)

- `cli/eval_suite.py` and `cli/authorship.py`: the generated ranking, vote and memory sentences
  (Decision 13).
- No flag changes. No other CLI builds the core with the removed parameters.

### Shared Layer (`src/colors_of_meaning/shared/`)

- No change.

### Outside `src/`

- README.MD, `docs/design.md`, `docs/cli.md`, `.specs/ROADMAP.md`, `bin/generate:528-531`.
- The five regenerated reports, their figures and `reports/data/authorship_scaling.json`.

## API Contracts

None. The API's palette query already ranks the whole corpus through
`CompareDocumentsUseCase.find_nearest_neighbors` and does not use the core. The OpenAPI snapshot
does not change.

## CLI Impact

- **No flag changes.** `eval`, `eval_suite`, `ablate`, `rate_distortion`, `compare_objectives`,
  `visualize` and `authorship` keep their flags. Their colour rows become exact.
- **Large runs are no longer trapped.** `eval` on `configs/base.yaml` (12,000 training
  documents) scores about 0.82 on AG News instead of 0.42.
- **Cosine checkpoint selection is vectorised.** `train` with `distance.metric: cosine` selects
  checkpoints through the vectorised cosine matrix. Its values differ from the per-pair ones by at
  most about 1e-14, and no committed config trains with cosine.

## Dependency Injection

No container change. The core already receives its `DistanceCalculator`. The search is obtained
from that calculator, so the core stays independent of the metric.

## Observability

`ColorHistogramRetrievalCore.fit` logs one INFO event with the correlation id, the metric name,
the number of training documents and the number of distinct histograms. The duplicate grouping
that caused the trap becomes visible in every run's log.

## Evidence from the investigation and trials

A nine-agent investigation measured each claim, and a critic re-measured two reports
(`rate_distortion`, `documents_rate_distortion`) and spot-checked the rest. A four-lens review of
these drafts re-ran the figures it questioned. The scripts and logs are in the session
scratchpad, not committed.

**Mechanism** (grounding, `hnswlib` v0.8.0 source):
- `hnswalg.h:117, 207-210, 1262-1264`: the seeded level draw and the entry-point rule.
- `hnswalg.h:470`: the heuristic drops a candidate only `if (curdist < dist_to_query)`.
- `hnswalg.h:395, 348, 1296`: the strict comparisons.
- `bindings.cpp:170-172`, `space_ip.h:18`: cosine is `1 - inner product` on normalised rows.
- Upstream: hnswlib #263 (maintainer: duplicates create "a highly disconnected graph"). Qdrant
  PR #10239, merged 2026-08-19, fixed the same island effect in Qdrant.

**Trap and approximation:**

| Measurement | Current core | Exact |
|---|---|---|
| AG News 12,000 W1 accuracy / MRR | 0.4199 / 0.4266 | 0.8207 / 0.8413 |
| AG News 12,000 JS accuracy | 0.4162 | 0.7991 (exact JS, but ordered by scalar arithmetic within 1e-7 of the k-th distance) |
| AG News 12,000 cosine accuracy | 0.4170 | 0.7987 (an exact-cosine top-100 shortlist, trial design B) |
| AG News 25,000 W1 accuracy (first 2,000 queries) | 0.782 | 0.819 |
| Smallest reproduction | 101 identical documents, then one other colour: its own query misses it | — |
| Exact cosine top 100 missing a closer W1 top-5 neighbour (AG 4k / IMDB / 20NG) | — | 43% / 96% / 87% |

The JS and cosine "Exact" cells do not use this spec's semantics and are not acceptance targets;
V5 checks Wasserstein only.

**Cost of exact search** (2 threads, shared machine, timings comparable only within one run):
- *Earth-Mover.* AG News at 4,000 took 314 s through HNSW against 10.8 s for the exact search in
  the same run (one bound). With both bounds, this design, it took 5.5 s in a separate run. The
  prune evaluates 6.9 to 179 Earth-Mover distances per query (AG News to IMDB), with 0 mismatches
  against brute force on 660 queries. Per query, the prototype's IMDB search was slower than HNSW
  plus re-rank (22 → 39 ms), while fitting dropped from 116 s to 7 s.
- *Jensen-Shannon.* An exhaustive pass against a batch prepared once takes about 6 / 13 / 26 ms
  per query at 5,340 / 12,000 / 25,000 synthetic references (1 to 20 colours each). Every row is
  bit-identical to `compute_distance_matrix` (design check, 200 queries each).
- *Cosine.* The vectorised sparse cosine takes about 0.05 ms per query at 3,200 references, at
  most 1.6e-14 from the per-pair scipy value.
- *Memory.* The prototype's Earth-Mover search structures took 0.6 to 4.5 MB, against 66 to
  413 MB for the dense float32 HNSW index. The prepared Jensen-Shannon batch holds references to
  the training histograms, not copies; the cosine sparse form was not measured. The dense training
  `ColoredDocument`s are kept (Out of Scope).

**Exposure of committed numbers.** The current core reproduces every committed colour cell
exactly, so each change below is the search alone. Exact predictions come from the trials'
design C (exact Earth-Mover, lower-index ties) and exact Jensen-Shannon k-NN; standard deviations
use each report's own convention (sample for `rate_distortion.md`, population for the sweep).

| Report and cell | Training size | Current | Predicted |
|---|---|---|---|
| `eval_results.md` AG News colour: accuracy / F1 / MRR / R@1 / R@5 / R@10 | 4,000 | 0.8157 / 0.8158 / 0.8466 / 0.7817 / 0.9343 / 0.9688 | 0.8185 / 0.8186 / 0.8435 / 0.7758 / 0.9347 / 0.9675 |
| `eval_results.md` IMDB colour, same cells | 4,000 | 0.5395 / 0.5391 / 0.7072 / 0.5270 / 0.9600 / 0.9960 | 0.5343 / 0.5338 / 0.7093 / 0.5262 / 0.9680 / 0.9982 |
| `eval_results.md` 20 Newsgroups colour, same cells | 4,000 | 0.1953 / 0.1901 / 0.3095 / 0.1835 / 0.4718 / 0.6525 | 0.1918 / 0.1864 / 0.3048 / 0.1775 / 0.4780 / 0.6465 |
| `rate_distortion.md` points table accuracy (JS, seed 42) at 3 / 6 / 9 / 12 bits | 1,000 | 0.6570 / 0.7380 / 0.7970 / 0.7480 | 0.6580 / 0.7360 / 0.8000 / 0.7310 |
| `rate_distortion.md` diagnosis, JS mean (sd) at 3 / 6 / 9 / 12 bits | 1,000 | 0.6240 (0.0580) / 0.7177 (0.0263) / 0.7777 (0.0253) / 0.7313 (0.0160) | 0.6240 (0.0580) / 0.7147 (0.0258) / 0.7820 (0.0238) / 0.7360 (0.0114) |
| `rate_distortion.md` diagnosis, W1 mean (sd) at 3 / 6 / 9 / 12 bits | 1,000 | 0.6240 (0.0580) / 0.7243 (0.0266) / 0.7967 (0.0153) / 0.7970 (0.0072) | 0.6247 (0.0569) / 0.7200 (0.0252) / 0.7990 (0.0161) / 0.7997 (0.0031) |
| `structure_objective.md` cosine_centred: accuracy / F1 / MRR / R@1 / R@5 / R@10 | 4,000 | 0.6303 / 0.6063 / 0.6542 / 0.5373 / 0.8259 / 0.8778 | 0.6079 / 0.5955 / 0.6826 / 0.5408 / 0.9021 / 0.9442 |
| `structure_objective.md` margin_ranking, same cells | 4,000 | 0.7354 / 0.7364 / 0.7746 / 0.6754 / 0.9089 / 0.9430 | 0.7390 / 0.7401 / 0.7802 / 0.6806 / 0.9153 / 0.9450 |
| `structure_objective.md` committed, same cells | 4,000 | 0.8138 / 0.8140 / 0.8340 / 0.7588 / 0.9300 / 0.9650 | 0.8156 / 0.8158 / 0.8340 / 0.7573 / 0.9334 / 0.9647 |
| `documents_rate_distortion.md` accuracy at 3 / 6 / 9 / 12 bits | 300 | 0.0533 / 0.0767 / 0.0800 / 0.0900 | 0.0733 / 0.0767 / 0.0800 / 0.0867 |
| `documents_authorship.md` colour accuracy / macro-F1 | 5,340 | 0.1083 / 0.1061 | 0.1098 / 0.1079 |
| `authorship_scaling.json` mean (std) at cap 60 / 150 / 300, 8 seeds | 5,340 at every cap (projectors trained on 5,340 / 13,339 / 25,452) | 0.1267 (0.0161) / 0.1407 (0.0118) / 0.1833 (0.0178) | 0.13125 (0.0168) / 0.1468 (0.0118) / 0.1848 (0.0183) |

- **Verdicts survive.**
  - *Rate-distortion.* Under exact Earth-Mover k-NN, Wasserstein still rises to 12 bits (by
    0.0007, about 2 of 3,000 queries), and Jensen-Shannon still peaks at 9 bits and drops at 12.
    The seed-42 JS line still peaks at 9 bits. The generated verdict and README's reading of it
    stand, but by a margin below the seed spread (about 0.01).
  - *Structure objective.* The adoption guard passes with a wider margin (+0.1311 against
    +0.1052 today; it needs −0.01 or more), and the ρ columns are untouched.
  - *Authorship.* Under `docs/design.md:257`'s rule at n = 1,320, the histogram stays not
    distinguishable from one colour per paragraph (gap 1.22 against 2.49; today 1.37 against
    2.48) and stays separated from one code per paragraph (3.72 against 2.60; today 3.87 against
    2.59). README's "within the noise" rests on the 22-work test set, not on that rule, and is
    re-checked in commit 7. The sweep's trend over caps holds (+0.054, 1.41×, most of it between
    150 and 300).
  - *Classification gaps.* AG News stays not distinguishable across the three colour rows (gaps
    up to 0.28 points against a margin of about 1.7); IMDB stays above chance (3.43 points
    against about 1.6), one code per document stays above the histogram (3.30 against about
    2.22), and one color per document stays not distinguishable from it (1.14 against about
    2.23).
- **Two retrieval conclusions are predicted to flip** (README.MD:94-97, margin
  2·√(SE₁² + SE₂²) at n = 4,000):
  - 20 Newsgroups recall@10 stops separating the histogram from one color per document: 0.6465
    against 0.6282, a gap of 1.83 against a margin of 2.15 (today 2.43, separating).
  - 20 Newsgroups recall@5 starts separating: 0.4780 against 0.4527, a gap of 2.53 against a
    margin of 2.23 (today 1.91, not separating).
  - AG News recall@10 (1.25 against 0.86) and 20 Newsgroups recall@1 (1.90 against 1.67) still
    separate. IMDB's random recall@5 floor, 0.9688, stays above the histogram's 0.9680.
- **Two moves come from the tie rule.** cosine_centred's 0.6303 → 0.6079 is driven by seed 43
  (0.512 → 0.402, −11.0 points), partly offset by seed 44 (0.668 → 0.7115, +4.35). On seed 43,
  1,097 training documents share one histogram, and its 5 lowest-index members split 2–2 between
  Sci/Tech and Sports with one World; rank order breaks the tie to Sci/Tech (Decision 2).
  `documents_rate_distortion.md`'s 3-bit 0.0533 → 0.0733 comes mostly from the order of tied
  neighbours.

**Checkpoint selector and sweep retraining.**
- Re-scoring the 24 cached sweep projectors with the current core reproduces the committed
  manifest's mean and standard deviation exactly.
- Retraining cap 60 for seeds 0 and 1 reproduced both cached projectors and codebooks byte for
  byte. That retrain ran at 2 threads; the cached files most likely came from torch's default
  8 threads. Whole-paragraph embeddings were identical at 1 and 2 threads. Gradient training at
  1 thread, which each `--scaling-workers` worker uses, was not compared.
- Retraining all 32 `compare_objectives` arm-seeds reproduced every cached file and every ρ bit
  for bit.
- The last full sweep, from the 2026-08-05 artifact timestamps, took about 10.9 h serially.
  `bin/generate` quotes ~7 h serial and ~2 h at 4 workers, both projections.

**The dense `hnsw` baseline is not trapped.**
- Its recall of the exact 5 nearest is 0.978–0.996. Exact search moves its accuracy by −0.05 to
  +0.03 points at the 4,000 budgets, and by −0.38 points on the authorship row.
- Its largest group of identical embeddings is 2, and its 384-dim unit vectors have no plateau.
- It reproduces every committed `hnsw` figure, so its rows serve as this change's control.

## Out of Scope (recorded follow-ups)

- **Making the dense `hnsw` baseline exact.** It is the named approximate baseline, measured
  untrapped and close to exact. Relabelling it would churn every `hnsw` row for no finding.
- **`EmbeddingRetriever.fit`'s dead `set_ef`.** `embedding_retriever.py:51` sets
  `ef = max(ef, num_elements)`, but `search` resets it to `max(ef, k)` at `:64`, so the dense
  retrieval figures are ef=50, not exhaustive. This is pre-existing and recorded for a later
  spec.
- **A tie-aware vote**, where every document at the k-th distance votes. It would make
  evaluation disagree with the checkpoint selector (Decision 2).
- **A mode that re-scores cached sweep projectors.** The owner chose the existing
  `--refresh-scaling` route (Decision 4).
- **Provenance in the scaling manifest**, such as per-seed accuracies and projector sha256s.
- **Freeing the dense float64 training histograms** the core keeps (about 819 MB at 25,000
  documents). Until then the saving is not realised in memory, and the docs keep saying so.
- **One arithmetic for scalar and batch distances.** Per-pair `compute_distance` and the batch
  `compute_distance_matrix` may differ in the last bits for Jensen-Shannon (already today) and
  for cosine (after this spec) (Decision 6).
- **The stale `.claude/skills` references.** `plan/SKILL.md:62`, `specify/SKILL.md:66` and the
  refactoring examples are awaiting a separate owner decision.

## Decisions

### Decision 1: exact k-NN under the configured distance (owner)

The owner chose exact k-NN over two alternatives:
- an exact cosine shortlist (15 lines). It removes the trap but stays approximate for
  Earth-Mover distance and flips `rate_distortion.md`'s Wasserstein verdict;
- patching HNSW by collapsing duplicates or raising `ef`. Islands of distinct near-duplicates
  still trap it, and `ef` only delays the trap as N grows.

### Decision 2: ties go to the earlier training document (owner)

- **The rule.** The k nearest are the first k of all training documents ordered by (distance,
  training index), computed with `np.lexsort((indices, distances))`, which numpy documents as a
  stable sort on the last key first. This is the selector's rule: a stable `argsort` over the
  full row.
- **What a tie is.** Two equal `compute_distance_matrix` values. Near-equal values, such as
  Jensen-Shannon values that differ only in rounding, keep the order their computed values give.
  On the authorship corpus 648 of 1,320 queries have neighbours within 1e-12 across the k=5
  boundary, and rounding them to 1e-9 before applying index order would change 1–15 predictions
  per projector. Those cells are therefore tied to the regenerating machine's arithmetic, as the
  projector's float32 colours already tie every report to it.
- **The vote** keeps `Counter.most_common`, so a label tie goes to the label met first in rank
  order.
- **Ties are common.** 2,574 of 4,000 AG News queries tie at the 5th neighbour, but the rule
  moves accuracy by at most 0.00025 there.
- **The known weakness.** For a degenerate projector, a large group of identical histograms
  votes through its first k members. This produces structure_objective's cosine_centred
  seed-43 drop. A tie-aware vote would need the selector to change too, which would re-select,
  and so retrain, the documents projector and the 24 sweep projectors.

### Decision 3: Sinkhorn ranks within the exact Earth-Mover top 100 (owner)

- **No valid bound.** A converged `sinkhorn2` is at least W1, up to its marginal tolerance
  (`stopThr`), because its plan is feasible to within that tolerance. At
  the default `reg=1.0` it stops unconverged at `numItermax=1000`, with marginal errors up to
  3.4e-2, and then reports values below exact Earth-Mover distance: by up to 5.80 on 11 of 300
  pairs, and by up to 0.0327 in 20 of 50 AG News queries. So no Earth-Mover bound bounds the
  computed Sinkhorn value from below.
- **Exhaustive is infeasible.** Exhaustive Sinkhorn costs about a minute per query at 4,000
  references.
- **The shortlist.** The search takes the training documents whose histograms are among the
  exact Earth-Mover nearest `max(k, 100)` distinct histograms, and ranks them by Sinkhorn
  distance, ties to the lower index. The trial used a 100-document shortlist (AG News 4,000,
  50 queries, top 10 equal to exhaustive Sinkhorn on all 50). The distinct-histogram shortlist
  contains it, and identical histograms get identical Sinkhorn values, so the result carries
  over. It is empirical only, so the docs call it approximate.
- **Where the size lives.** It is a module constant, `SINKHORN_SHORTLIST_SIZE = 100`, in
  `wasserstein_distance_calculator.py`, not a flag. The generated sentences format it, reached
  through `distance_calculator_factory.py`, because `test_architecture.py:742-792` forbids an
  interface module from importing a concrete calculator. No committed run uses Sinkhorn.

### Decision 4: the manifest is refreshed by `--refresh-scaling` (owner)

The authorship stage runs with `--refresh-scaling`, retraining and re-scoring all 24 sweep
projectors through the existing route; no new CLI mode. The stage's wall time is recorded.

It runs at `--scaling-workers 4`. Each worker pins torch to one thread
(`authorship_scaling_sweep.py:61`). Gradient training at one thread was never compared with the
cached files (Evidence), so the per-file sha256 comparison is the check. Before the full run, one
projector (cap 60, seed 0) is retrained at one thread and compared. The route is the
investigation's `retrain_sweep_cap60.py`, which is scratch-only: it trains through the
authorship CLI's and the sweep's own code, reads sentence embeddings from its cache (shown
thread-independent), and sets torch's thread count from `TORCH_THREADS`, run as 1. A mismatch
then shows within minutes rather than after hours, and the owner decides whether to proceed.

### Decision 5: the search belongs to the distance calculator

How to find the nearest references depends on the metric: Earth-Mover's bounds, a prepared
Jensen-Shannon batch, a sparse cosine form. So the `DistanceCalculator` port gains
`index_references(references) -> NearestReferenceSearch`, and the core stays metric-agnostic.

- **The default.** `ExhaustiveNearestReferenceSearch` scores one query row through
  `compute_distance_matrix` and orders it by `nearest_by_distance_then_index`. It is exact for
  any calculator, including test doubles.
- **Overrides.** Each production calculator overrides it to prepare its references once.
- **The contract.** `nearest(query, k)` returns `[]` for `k ≤ 0` and `min(k, n)` (index,
  distance) pairs otherwise. `nearest_by_distance_then_index` slices with `max(k, 0)`, since a
  negative slice would return all but the last entries.
- **Placement.** This edits the existing port file rather than adding a new port module. The
  `NearestReferenceSearch` ABC lives next to `DistanceCalculator`, because only a calculator
  produces one.

### Decision 6: exactness is defined by `compute_distance_matrix`

The selector ranks by `compute_distance_matrix`, so evaluation does too.

- **Jensen-Shannon.** The prepared search computes each query's row with the matrix's own
  `_distance_block`. That is bit-identical in the design check.
- **Cosine.** The matrix becomes vectorised, and the search uses the same per-query function, so
  the two agree bit for bit.
- **Why not scipy's per-pair cosine.** Some mathematically equal distances come out unequal
  through scipy's per-pair cosine: references whose mass falls on query colours in equal amounts,
  such as one-hot references on equally weighted query colours. Their order is then rounding
  noise rather than index order. The design check found this on 10 of 80 synthetic queries, and
  the vectorised form tied those cases, so they fall back to index order. The vectorised form
  was also identical on references that share no colour with the query. No wider claim is made.
- **Earth-Mover.** The matrix is the per-pair loop, and the search evaluates the same
  `distance_between_supports`.
- **The scalar path.** `compute_distance` (compare, query, API) keeps its per-pair arithmetic.
  For Jensen-Shannon and cosine it may differ from the matrix in the last bits, as it already
  does for Jensen-Shannon today. Corpus search orders by those scalar values with a stable sort,
  so it applies the same rule to values that can differ in the last bits.

### Decision 7: Earth-Mover lower bounds and their tolerance

For each reference the bound is the larger of two valid lower bounds:

- **The axis-marginal bound**, `sqrt(Σ over L, a, b of W1_axis²)`. For an optimal coupling π,
  each `W1_axis ≤ E_π|X_i − Y_i|`. By Jensen's inequality on the Euclidean norm,
  `sqrt(Σ (E_π|X_i − Y_i|)²) ≤ E_π‖X − Y‖ = W1`.
- **The relaxed Earth-Mover distance (RWMD).** This is the larger of the two one-sided "move each
  unit of mass to its nearest colour" costs (Kusner et al., ICML 2015), computed from the same
  `ot.dist` costs `emd2` uses.

**The walk.** The search evaluates references in ascending (bound, index) order. Once it holds
k references, it stops at the first reference whose bound exceeds the k-th distance plus
`BOUND_TOLERANCE`, keeping the best k ordered by (distance, index).

- **Why a tolerance.** `ot.dist` computes the squared cost as `a² + b² − 2ab`. For two distinct
  palette colours almost on top of each other, that cancellation can make the computed cost
  smaller than the true one. The marginal bound uses exact coordinate differences, so it can
  exceed the computed Earth-Mover distance by the same amount. Since the masses sum to 1, the
  excess is at most the largest per-cost undershoot.
- **How large.** For Lab coordinates the undershoot is at most about
  `sqrt(13 · u · R²) ≈ 7.9e-6`, with `u = 2⁻⁵³` and `R² = 100² + 128² + 128²`. Measured: up to
  3.8e-6 to 4.9e-6 for near-coincident pairs at the Lab corners, and 9.5e-7 (direction not
  recorded) on the k-means palette.
- **Why 1e-4.** It is about 13× the analytic bound and 20× the largest measurement, where 1e-5
  would be only 1.3× and 2×. A larger tolerance only evaluates a few more references; it cannot
  make the result inexact, and Lab distances are of order 1 to 100, so the cost is not
  measurable.
- **What is checked.** The property test draws palettes with near-coincident pairs at the Lab
  extremes and checks `bound ≤ distance + BOUND_TOLERANCE`.

### Decision 8: identical histograms are scored once

The core keys each training histogram by its bin count, its used colours and their masses, the
last two as bytes. It searches the distinct histograms, numbered by first occurrence, for the k
nearest. It then expands each to its first k members and keeps the k smallest (distance, index)
pairs. With the bin count in the key, two documents from different codebooks are never merged,
and `index_references` rejects the mixture as the calculators already do.

This is exact. If document x of group G is among the k nearest documents, any group ranked
before G under (distance, first member) contributes its first member ahead of x. Fewer than k
groups can therefore rank before G, so G is among the k nearest groups.

### Decision 9: the HNSW parameters are removed

`num_candidates`, `M`, `ef_construction` and `ef` have no meaning without the index, and no
production caller passes them. They are removed rather than ignored. The test callers keep their
scenarios without them:
- `test_color_histogram_retrieval_core.py`'s helpers `_core` (`:27`) and
  `_core_of_unequal_code_count_documents` (`:100`), which also serve three tests that stay
  (`:75`, `:80`, `:113`);
- the two integration tests at `test_pipeline_integration.py:463-494`;
- `test_color_histogram_classifier.py:404`, which is deleted with the index-construction tests.

The test run, not mypy, is the evidence for test callers: `tox` runs `mypy src`.

### Decision 10: the dense `hnsw` baseline is left alone

See Evidence. It stays the documented approximate baseline, and its byte-stable rows are the
regeneration's control. Its determinism statement in `docs/design.md:275` stays.

### Decision 11: the checkpoint selector is left unchanged

It is already exact. Routing it through `index_references` would trade its 1,024-query blocks for
per-query calls, and a regression there would re-select the documents projector and the sweep.
The selector agreement test (Acceptance Criteria) pins the shared rule instead.

### Decision 12: which committed files change

| File | What changes |
|---|---|
| `reports/eval_results.md` | colour rows (all metrics); the ranking, vote and memory sentences; the seconds column (timing churn) |
| `reports/rate_distortion.md`, `reports/figures/rate_distortion.png` | the points table's accuracy column and the diagnosis table; the verdict sentences' values; the figure's accuracy line |
| `reports/structure_objective.md`, `reports/figures/structure_objective.png` | downstream accuracy, F1, MRR and recall cells; the adoption sentence's two accuracies; the figure's version stamp |
| `reports/documents_rate_distortion.md`, `reports/figures/documents_rate_distortion.png` | colour-VQ accuracy cells and markers |
| `reports/documents_authorship.md` | the colour row; the ranking and memory sentences; the scaling section's numbers |
| `reports/data/authorship_scaling.json` | each cap's mean and std |
| README.MD, `docs/design.md:197-198`, `:213-217`, `:287-289` (hand-edited) | every quoted number from these reports, and every gap, ratio and margin derived from them; any "not distinguishable", "separates", "above" or "below" conclusion whose direction changes is reworded; the sweep timing |
| `bin/generate:528-531` (hand-edited) | the sweep's measured times |
| `.specs/049-exact-colour-knn/SPEC.md` | the verification section |

No scaling figure exists. `interpretability.md`, `story_compass.md`, `grounding_audit.md`, the
book and the lossless and documents figures are not regenerated, because their stages do not use
the colour core. Any other difference found at regeneration is investigated before committing.

### Decision 13: the claims that change

The generated sentences, by distance:

| Distance | Ranking sentence (`eval_suite.py`; `authorship.py` says "paragraph" and "colours") |
|---|---|
| `wasserstein` | Color rows rank every training document by exact Earth-Mover distance over the colors each document uses; a distance tie goes to the earlier training document. |
| `jensen_shannon`, `cosine` | Color rows rank every training document by {distance} distance between the smoothed histograms; a distance tie goes to the earlier training document. |
| `sinkhorn` | Color rows rank by entropic (Sinkhorn) Earth-Mover distance only the training documents whose histograms are among the {max(k, 100)} nearest distinct histograms by exact Earth-Mover distance, so the ranking is approximate; a distance tie goes to the earlier training document. |

The sites:

| Location | Today | After |
|---|---|---|
| README `:21-22`, `:39-40`, `:88-89`, `:141`, `:222` | shortlist by approximate HNSW cosine, then re-rank | ranks every training document by the distance; the tie rule |
| README `:73-74` | "votes among its five nearest after re-ranking" | "votes among its five nearest" |
| README `:81-82`, `:225`; `docs/design.md:296-297` | "the evaluation index holds a dense 4,096-bin histogram", "for the cosine shortlist" | "colour evaluation keeps each training document's dense 4,096-bin histogram, so the saving is not realised in memory" |
| `docs/design.md:8-9`, `:223-224`, `:243` | shortlist, ties kept in shortlist order | exact ranking, the tie rule |
| `docs/design.md:275` | "seeded single-thread HNSW build" as evaluation's determinism | colour rows rank exactly with no index; the hnsw baseline's index is built seeded and single-threaded; deterministic forward pass; exact EMD |
| `docs/design.md:315` | future work: "exhaustive exact Earth-Mover search without the cosine shortlist" | removed (shipped) |
| `docs/design.md:44` (ports table) | `DistanceCalculator` row | also names `NearestReferenceSearch`: the exhaustive default in the domain, and the prepared Jensen-Shannon, cosine, lower-bounded Earth-Mover and Sinkhorn searches |
| `docs/cli.md:153` | `sinkhorn`: "the only approximate one" | adds: its colour k-NN ranks only the training documents whose histograms are among the max(k, 100) nearest distinct histograms by exact Earth-Mover distance |
| `docs/cli.md:321-322`, `:515-516` | shortlist wording | exact ranking and the tie rule; under `sinkhorn`, the same max(k, 100) wording as `:153`, "so the ranking is approximate" |
| `eval_suite.py:79-85`, `:527-530`; `authorship.py:73-76`, `:396-399` | generated shortlist sentence | the sentences above |
| `eval_suite.py:91-92` | vote "among the {k} nearest after re-ranking" | "among the {k} nearest" |
| `eval_suite.py:154`; `authorship.py:484` | "The color index holds a dense …-bin histogram per document" | "Color evaluation keeps a dense …-bin histogram per training document" (paragraph, colour) |
| `bin/generate:528-531`, README `:482-484` | ~7 h serial / ~2 h at 4 workers | measured times with worker counts; spec 038's projection kept as its own claim in README |
| `.specs/ROADMAP.md` | entries up to 048; the 044 entry discloses the cosine shortlist | a 049 entry that records the exact search and supersedes that disclosure |

The `hnsw` rows' "approximate cosine similarity (HNSW)" wording stays (Decision 10). Doc text
that describes Sinkhorn uses the max(k, 100) wording above and never "shortlist" or "re-rank",
and the docs name no class or constant containing "Shortlist", so the doc guard's negative check
can run on lowercased text.

### Decision 14: the scaling sweep spawns its workers (owner, during implementation)

The first regeneration of this spec's tree crashed in the authorship stage. Its parent process
evaluates the held-out table first, which encodes sentences with torch, and then
`create_scaling_process_pool` forked four workers. On the development VM (aarch64) the workers
crashed (the parent recorded two SIGSEGV exits and one SIGTERM), and the parent then waited on the
broken pool for four hours instead of failing. A re-run under Python's fault handler showed all
four forked workers segfaulting in a torch `Linear` forward pass while encoding sentences. Main
runs in the same order, so the fault predates this spec. Spec 038's four-worker cap-60 run in
August used the same order and completed, so why the fork now crashes is not established: torch
is 2.12.1 in both locks, while sentence-transformers has moved from 5.6.0 to 6.3.0, transformers
from 5.14.1 to 5.25.1 and tokenizers from 0.22.2 to 0.23.3. A scratch reproduction (the parent
encodes sentences, then four pool workers encode) breaks the pool under `fork` and completes
under `spawn`. The owner chose to fix it here: the pool starts its workers with `spawn`. Each worker is a fresh interpreter with one torch thread, the setting
the V4a retrain reproduced byte for byte. A spawned worker inherits neither the parent's logging
configuration nor its correlation id, both of which a forked worker had for free, so each
training's "Completed scaling sweep training" line would be dropped. The pool's initializer
therefore pins the torch thread, configures the JSON-lines logging and binds the correlation id
the parent passes it, and a test runs a real spawned worker to check the id arrives.

## Open Questions

None blocking. The authorship sweep runs at `--scaling-workers 4` unless the owner prefers a
serial run, which matches the last full measurement but takes about 11 h.

## Verification of the implementation

The implementation was verified on the development VM (aarch64, 8 CPUs) from 2026-12-29 to
2026-12-30, with the tox environments from `uv.lock` and the CI toolchain (tox 4.71.1, tox-uv 1.40.1, uv
0.14.0). Each commit was written test first on its parent's tree and snapshotted from the working
tree. Commits 1 to 4 were then reviewed adversarially from four angles (exactness against brute
force, the SPEC, the tests, the gate), and each finding was checked by a separate verifier
before it was fixed. Commits 6 and 7 were reviewed the same way from three angles (the hand-edited
numbers, the spawn fix, this section's claims).

- **Gate after every commit.** Each commit, and `main` for comparison, was checked out into a
  clean worktree without `artifacts/` and `documents/`, as in CI. Each passed
  `shellcheck -x ./*.sh bin/*` and the full `tox` gate, with every static gate green, coverage at
  100.00% and 4 skipped:

  | Commit | Passed | | Commit | Passed |
  |---|---|---|---|---|
  | `main` | 3,890 | | 4 | 4,048 |
  | 1 | 3,903 | | 5 | 4,060 |
  | 2 | 3,982 | | 6 | 4,064 |
  | 3 | 4,021 | | 7 | 4,064 |

- **The regression tests fail on `main` (V1).** Run against c05b7b6's `src/`, the committed core
  test module gives 6 failures and 15 passes, not a collection error. The failures are the three
  duplicate-island regression tests, the exhaustive-ranking property's Jensen-Shannon case (its
  Wasserstein and cosine cases pass on `main`), the fit-event log and the separate-bin-count
  case.
- **CI's own script (V3).** Commit 7's code ran `./bin/test` (ansible-lint, shellcheck, `tox`) in
  the arm64 builder image from a clean clone. ansible-lint passed with 0 failures, and `tox` passed
  with 4,064 tests passed and 4 skipped at 100%.
- **Exactness (adversarial review).** Against brute force no search returned a different ranking:
  Jensen-Shannon and cosine are bit-identical to `compute_distance_matrix` across batch
  compositions and the 512-query chunk; the Earth-Mover bounds never exceed the true distance by
  more than 4.3e-6, against the 1e-4 tolerance; the core's grouping and the Sinkhorn shortlist
  match their oracles. The review's confirmed findings were fixed in the commit they belong to:
  - `eval_suite`'s Sinkhorn sentence took the depth from the retrieval cut-offs even in a
    classification-only suite. It now states the classification depth, max(k, 100), and under
    `--task both` adds the retrieval depth when that differs ("among the 100 (150 in retrieval)
    nearest distinct histograms"). This extends Decision 13's single max(k, 100) wording.
  - The cosine search overflowed to NaN above a smoothing constant of about 2e152. The prepared
    references now scale by max(1, epsilon), bit-identical for epsilon up to 1.
  - The relaxed Earth-Mover bound built a query-colours × reference-colours array. It now
    reduces one query colour at a time, with bit-identical bounds: a 133-colour query against
    4,000 references went from 58.8 ms and 72.5 MB peak to 23.3 ms and 13.4 MB.
  - Eleven test weaknesses were closed, each by a test that kills a written mutant: no clip,
    per-pair arithmetic, no overflow scale, group-order expansion, one member per group, ties to
    the higher index, exact scoring under Sinkhorn, insertion by distance only, a signed
    centroid gap, a reversed search tie rule and an authorship depth that ignores k.
- **One sweep projector retrained exactly (V4a).** At one torch thread, seed 0 at cap 60
  retrained to the byte-identical projector (sha256 `2a26faaf…333ab`) and codebook
  (`ae651921…a4c1`) of `artifacts/scaling_sweep`, selecting epoch 27.
- **Regeneration (V4).** `./bin/generate --only eval-suite --only rate-distortion --only
  structure-objective --only documents-rate-distortion --only authorship --refresh-scaling
  --scaling-workers 4` ran in a worktree with real copies of `artifacts/` and `documents/` and
  the CI toolchain. eval-suite took 3,171 s, structure-objective 1,773 s, rate-distortion 614 s
  and documents-rate-distortion 58 s on commit 5's tree. The authorship stage first crashed
  (Decision 14), and after commit 6 it took 15,020 s (4 h 10 min) at 4 workers. Only
  Decision 12's files changed, and each as predicted:
  - every cell of the per-cell table matches its prediction to 4 decimal places, including the
    sweep's means and population standard deviations (0.13125, 0.1468, 0.1848; 0.0168, 0.0118,
    0.0183);
  - `eval_results.md`'s 15 control rows are byte-identical with the seconds column masked, and
    `structure_objective.md`'s ρ columns are byte-identical; `structure_objective.png` did not
    change;
  - the colour rows' evaluation time fell: AG News 223.0 s to 91.9 s, IMDB 643.8 s to 423.1 s,
    20 Newsgroups 487.4 s to 421.7 s;
  - all 24 retrained sweep projectors and their 24 codebooks are byte-identical to
    `artifacts/scaling_sweep`, so the sweep's numbers move only through the exact search.

  The conclusions that changed, each re-checked against `docs/design.md`'s margin:
  - 20 Newsgroups recall@10 no longer separates the histogram from one color per document (gap
    1.83 points against a margin of 2.15), and recall@5 now does (2.53 against 2.23), as the
    SPEC predicted. AG News recall@10 (1.25 against 0.86) and 20 Newsgroups recall@1 (1.90
    against 1.67) still separate.
  - On AG News the three colour rows are at most 0.3 points apart (was 0.2), against a margin of
    1.7, and trail TF-IDF by 4.45 to 4.73 points and the full embedding by 7.05 to 7.33.
  - On IMDB the histogram is 3.43 points above chance (margin 1.6) and one code per document 3.30
    points above the histogram (margin 2.22). 20 Newsgroups reaches 3.8× the uniform rate and
    3.6× the majority rate.
  - The authorship histogram reaches 11.0%, 26.2 points below TF-IDF and 13.7 below the full
    embedding; the sweep's cap-300 checkpoints average 0.185, 6.2 points below it. The sweep
    rises by +0.054, 1.41×, most of it between 150 and 300.
  - Every other direction holds: rate-distortion's verdicts, the adoption guard (+0.1311), each
    control comparison (one color per document not distinguishable from the histogram on any
    task, one code per document above it on IMDB and not distinguishable on AG News or 20
    Newsgroups, authorship differences within the noise of a 22-work test set), and the IMDB
    random-ranking floor above the histogram's recall@5.
  - The adversarial review of commits 6 and 7 found that `docs/design.md` called one code per
    document "not distinguishable" from the histogram "elsewhere", which the binomial rule
    contradicts on authorship (3.72 points against 2.60). The sentence and the Metrics paragraph
    now state the 22-work convention spec 044 set for authorship. This predates the spec.

  `bin/generate` and README now state measured sweep times: about 11 h at one worker (the
  2026-08-05 run) and 4 h 10 min at four (this run).
- **The `eval` trap (V5).** `tox -e eval -- --config configs/base.yaml` (AG News, 12,000
  training documents) on the final tree: accuracy 0.8207 and macro-F1 0.8209 in 378 s, against
  0.4199 on c05b7b6 and the 0.8207 the investigation measured for an exact search.
- **Suite time (V6).** On a quiet machine, back to back, the gate's pytest step took 67.34 s on
  `main` and 91.68 s on commit 7's code, 24.34 s more. The slowest new test, a spawned worker in
  a subprocess, takes about 3.5 s.
- **Deviations from the PLAN**, recorded as they were made:
  - Commit 6 was added (Decision 14), so the regeneration is commit 7. The scaling pool's
    workers are spawned, not forked, and its initializer, renamed `prepare_scaling_worker`, also
    configures logging and binds the parent's correlation id. The authorship regeneration ran on
    commit 6's code before that initializer change, which alters no computation.
  - The `eval_suite` depth sentence states the retrieval depth apart when it differs, as above.
