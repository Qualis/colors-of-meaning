# Feature: Stronger test oracles

## Overview

Review fix #6 asked to "strengthen the tests: known reference values (sRGB red → Lab 53.24 / 80.09
/ 67.20), property tests, a few un-mocked integration tests". The review's evidence (finding 8) was
that 14 of 16 code mutations went undetected, that mocks hid real crashes, and that the two
import-cycle architecture tests could not fail.

The investigation for this spec re-checked every finding on `main` (9d5f9c9), after specs 042-046
had changed the code, and looked further. All results below were reproduced in private copies,
then re-checked by a second, adversarial agent:

- **Mutations.** 45 of 62 hand-written mutations survive the whole suite (2,571 passed, 4
  skipped), with 100% branch coverage and `--random-order`. They include the review's examples (an
  sRGB gamma of 2.2, a D65 → E white point, swapped a/b axes, a ΔE that ignores b, TF-IDF always
  predicting class 0, palette weights ignored) and others the review did not try. The colour-VQ
  distortion, the ΔE axis of the rate-distortion figure, can be zeroed. gzip's rate can be reported
  in bytes instead of bits. The HNSW baseline can collapse to 1-nearest-neighbour. HNSW and the
  colour index can attach labels to the wrong rows. NDCG@k can ignore k, TF-IDF's training labels
  can be misaligned, and the 4,096-colour grid can shift on its a axis. None of these fails a test.
  mutmut, run over 14 numeric modules, scores 84.4% (1,200 of 1,421 mutants killed). Of the 221
  survivors, 126 are real gaps in the tests.
- **The review's reference value is necessary but not enough.** sRGB red → Lab kills the
  white-point, a/b-swap and a-scale mutants, but not gamma 2.2. A pure primary is exactly 0 or 1
  in linear light, whatever the exponent. A mid-tone reference (grey 128 → L 53.5850) is needed.
- **Mocks hide faults.**
  - Real hnswlib raises when k exceeds the training rows; every HNSW test patches `hnswlib.Index`.
  - The confusion-matrix renderer raises when a named class is absent. The t-SNE renderer raises
    for one document, and when every histogram is identical it crashes the Python process with a
    segmentation fault. Every test of those renderers patches `plt`, so none of this is reached.
  - A NaN embedding or weight silently becomes the valid colour (100, 127, 127), and a NaN
    checkpoint is selected and saved.
  - `epochs=0` crashes one mapper and silently trains nothing in the other two.
  - A test named for label-count validation validates nothing.
  - An `Infinity` weight in `POST /query/palette` returns 500, and so does any non-finite number
    in a field that fails validation.
  - Comparing two `ColoredDocument`s with `==` raises.
  - A property test the trial wrote found one more: the per-pair Jensen-Shannon distance
    returns NaN for half of all near-identical pairs, where the batched path returns 0.
- **Architecture tests.** Neither import-cycle test can fail, because pytest-archon hands the
  predicate the direct-import map, not its closure. No rule stops infrastructure importing the
  interface layer outside `dataset/`. Domain and application are guarded against frameworks one
  package at a time, and four predicates that read as transitive check direct imports only.
- **Weak checks.**
  - 40 tests check only an argument-less `assert_called_once()`, and 22 more check only a call
    count.
  - 13 assert an invariant the object's constructor already enforces, so the assertion cannot
    fail.
  - 938 test doubles are unspecced `Mock()`s, against 14 specced ones.
  - 80 random draws in 10 test files use numpy's unseeded global RNG, so some results change
    between runs. One mutant's fate depends on that draw. The determinism tests' 2 draws are
    seeded on purpose.
- **Environment.** Three `train` and `interpretability` CLI tests construct a real 20 Newsgroups
  adapter, which downloads the dataset when the local cache is absent, as on a fresh CI runner.
  Nothing stops a missed patch reaching the network.
- **Rules.** 1,313 of 2,502 test names lack `_when_`, and 6 lack `test_should_`. 44 tests have
  three or more checks, and 6 more hide 31 assertions in helpers. The TDD command CLAUDE.md
  documents, `tox -- tests/x.py`, always fails the 100% coverage gate.

On 2026-12-24 the owner chose:

1. **Hypothesis** for property tests, with one deterministic profile.
2. **Fix the faults** that un-mocked tests expose in this spec, except where a fix would change a
   committed report or figure. Those fixes are recorded as follow-ups.
3. **Reword CLAUDE.md's test rules** to match what the gate will enforce: names start
   `test_should_`, adding `_when_<condition>` where a condition distinguishes the case. A gate test
   enforces the prefix, and multi-assert tests whose assertions are unrelated are split.
4. **An opt-in mutation-testing environment** (`tox -e mutation`, mutmut 3), scoped to the numeric
   modules and run by hand, never in the PR gate.

Four trials then checked the decisions against the real gate, in private copies, before this spec
was written:
- Hypothesis 6.177.1 passed the full gate.
- mutmut 3.10 ran the whole scope in about 6.5 minutes.
- A prototype API fix turned every non-finite request into a schema-valid 422.
- The naming and assertion gates were prototyped and passed with their fixes applied.

The trials also traced each fault fix against what `bin/generate` runs. Only one would change a
committed file, and it is deferred (Decision 4). For the Jensen-Shannon fix, the trial inferred
no change rather than measuring it, and the fix keeps scipy's arithmetic so that only today's
NaN results can change.

## User Stories

- As an evaluator, I want the colour conversion, distances, metrics and bit accounting pinned to
  values computed independently of the code, so a wrong constant fails a test instead of silently
  changing every result.
- As a maintainer, I want property tests that state the invariants (round trips, metric axioms,
  histogram mass, nearest-colour quantisation, bit counts) and search for counterexamples, so the
  gate finds edge cases before users do.
- As a researcher running a CLI, I want bad input (k larger than the data, one document, NaN,
  `epochs=0`, mismatched labels) to fail at once with a message that names the problem, and never
  to segfault or silently save NaN weights.
- As an API consumer, I want any non-finite number in a request to get 422, not 500.
- As a maintainer, I want the architecture tests to fail when an import cycle or a forbidden
  import is introduced, so the layer rules hold.
- As a contributor, I want CLAUDE.md's test rules to say what the gate enforces, and its focused
  test command to be one that can pass.
- As a maintainer, I want to measure on demand how many mutations of the numeric code the suite
  catches, so the strength of the tests can be re-checked as the code changes.

## Prerequisite

None. The branch starts from `main` at 9d5f9c9 (PR #33). It also carries the one-line spec 046
update: the result of PLAN task 14, main's first multi-arch publish.

## Acceptance Criteria

### Reference values

- [ ] The expected values below are literals in the tests. They were computed by a separate
      implementation written from the standards, not by calling the code under test, and matched
      by two independent computations during the investigation. The project's convention is sRGB
      (IEC 61966-2-1 companding), Bruce Lindbloom's 7-decimal sRGB matrix, the D65 2° white point
      95.047 / 100 / 108.883, and CIE 1976 L\*a\*b\* with no chromatic adaptation. The test names
      say so. CSS Color 4 `lab()` uses D50 and Bradford adaptation, so its values are not used.
- [ ] `rgb_to_lab` matches, to `abs=1e-3` per component:

      | sRGB | L\* | a\* | b\* | Mutant it kills |
      |---|---|---|---|---|
      | (255, 0, 0) | 53.2408 | 80.0925 | 67.2032 | white point, a/b swap, a × 0.9 |
      | (0, 255, 0) | 87.7347 | −86.1827 | 83.1793 | |
      | (0, 0, 255) | 32.2970 | 79.1875 | −107.8602 | |
      | (255, 255, 255) | 100.0000 | 0.0000 | 0.0000 | |
      | (0, 0, 0) | 0.0000 | 0.0000 | 0.0000 | |
      | (128, 128, 128) | 53.5850 | 0.0000 | 0.0000 | gamma 2.2 |
      | (200, 100, 50) | 53.6295 | 36.3058 | 45.3795 | gamma 2.2 (chromatic) |
      | (100, 100, 100) | 42.3746 | 0.0000 | 0.0000 | companding threshold 0.4045 |
      | (40, 40, 40) | 16.1144 | 0.0000 | 0.0000 | `_lab_f` threshold δ² |

      The tolerance covers the 7-decimal matrix rounding (at most 3.5 × 10⁻⁵ from the exact
      matrix), and is about 30 times smaller than the closest mutant's effect (0.033).
- [ ] `lab_to_rgb` maps (53.5850, 0, 0) → (128, 128, 128); (53.2408, 80.0925, 67.2032) →
      (255, 0, 0); and (5, 0, 0) → (17, 17, 17), which kills the `_lab_f_inv` slope mutant.
- [ ] `delta_e` is CIE76. ΔE((50, 0, 0), (53, 4, 12)) = 13, a Pythagorean quadruple, and
      ΔE((50, 0, 0), (60, 10, −20)) = √600 = 24.4948974278.
- [ ] `LabColor` rejects each of the six just-out-of-range values (L −0.001 and 100.001; a
      −128.001 and 127.001; b −128.001 and 127.001) and accepts the corners (0, −128, −128) and
      (100, 127, 127).
- [ ] Jensen-Shannon distance, natural log, with no smoothing: JS([1, 0], [0, 1]) = √ln 2 =
      0.8325546112 on both the pair and batch paths. With the default smoothing (1e-8) it is
      0.8325544945. EMD with Sinkhorn regularisation 0 equals the exact EMD (√5 for the
      three-colour test palette).

### Every surviving mutation is killed

- [ ] Each of the 45 surviving mutations listed in [Evidence](#evidence-the-45-surviving-mutations),
      applied on its own, fails at least one test in the whole suite. The killing tests check the
      observable result: a value, a list or an exception, never only that a call happened.
- [ ] Every new oracle is shown to fail, at HEAD or under its mutation, before it is relied on.
      One trial found 50 tests passing vacuously, because a test builder made malformed JSON
      that HEAD also rejected with 422. The one exception is a regression row: a case that is
      already correct at HEAD, kept beside a fault it resembles. The PLAN names each one.
- [ ] The one mutation whose target is dead code (`compute_autocorrelation` returning a constant)
      is killed by deleting the dead code (see [Dead code](#dead-code)).
- [ ] The before and after results of the hand-run mutations are recorded in
      [Verification](#verification-of-the-implementation). The scratch harness is not committed;
      `tox -e mutation` is the committed instrument.

### Property tests

- [ ] `hypothesis` is in the `testing` extra and `uv.lock` (6.177.1, inside the 7-day
      `exclude-newer` window; its one dependency, `sortedcontainers`, is already locked). The lock
      is regenerated with the gate's uv 0.14.
- [ ] One settings profile is registered and loaded unconditionally by a new
      `tests/conftest.py`: `derandomize=True`, `database=None`, `deadline=None`,
      `print_blob=True`, `max_examples=100`, and the `too_slow` health check suppressed, as in
      Hypothesis's own `ci` profile. pytest loads that conftest before Hypothesis prints its
      header, so the header names the profile, and `--hypothesis-profile` is honoured. The VM, the
      builder image and CI therefore generate the same cases whether or not `CI` is set (tox 4
      hides `CI`, which Hypothesis would otherwise use to switch profiles).
- [ ] Tests assert the loaded profile's name and settings, so it cannot drift silently.
- [ ] `.hypothesis` is added to pytest's `norecursedirs`. Without it, every second local run fails
      at collection under `-W error`, while CI's fresh checkout stays green. `.hypothesis/` is
      git-ignored.
- [ ] Property tests follow CLAUDE.md, not the property-based-testing skill, where the two
      conflict: no docstrings or comments, and settings only from the profile. Edge cases (NaN,
      ±∞, −0.0, 0 and 255, and every shrunk counterexample) are pinned with `@example`, because a
      derandomised run of 100 examples may never draw them. Function-scoped fixtures are not
      combined with `@given`.
- [ ] Tolerances come from error analysis, not from a passing run: grey chroma 10⁻⁴ (the largest
      measured is 1.8 × 10⁻⁵, from the matrix's Y row summing to 1.0000001), and single-colour EMD
      against ΔE 10⁻⁵ (POT's `ot.dist` loses up to 3.8 × 10⁻⁶ by expanding a² + b² − 2ab).
- [ ] These properties hold for generated inputs:

      | # | Property | Module |
      |---|---|---|
      | P1 | `lab_to_rgb(rgb_to_lab(c)) == c` for every 8-bit sRGB colour | `shared/lab_utils.py` |
      | P2 | Neutral greys have a chroma below 10⁻⁴, and L\* rises with the grey level | `shared/lab_utils.py` |
      | P3 | `delta_e` equals `math.dist` of the Lab coordinates; it is symmetric, zero for equal colours, and obeys the triangle inequality | `shared/lab_utils.py` |
      | P4 | `LabColor.from_unclamped` equals `numpy.clip` of the input to the Lab ranges for any finite input, and rejects any non-finite input | `domain/model/lab_color.py` |
      | P5 | `ColorCodebook.quantize` returns a palette index whose colour is as near as the brute-force nearest | `domain/model/color_codebook.py` |
      | P6 | `ColoredDocument.from_color_sequence` gives `bincount(sequence) / len(sequence)` | `domain/model/colored_document.py` |
      | P7 | The palette-query histogram puts each quantised bin's share of the total weight in that bin | `application/use_case/query_by_palette_use_case.py` |
      | P8 | Colour-VQ compression costs `n × ⌈log₂ bins⌉` bits, and its distortion is the mean ΔE from each colour to its brute-force nearest palette colour | `application/use_case/compress_document_use_case.py` |
      | P9 | EMD is symmetric, zero for identical histograms, and equal to the ΔE between the two palette colours for two single-colour histograms | `infrastructure/ml/wasserstein_distance_calculator.py` |
      | P10 | Jensen-Shannon distance is symmetric, finite, zero for identical histograms and at most √ln 2; the batched matrix equals the pairwise distances | `infrastructure/ml/jensen_shannon_distance_calculator.py` |
      | P11 | Recall@k equals the share of queries whose label appears in the first k results (an independent count), and never falls as k grows; MRR and NDCG@k lie in [0, 1] | `infrastructure/evaluation/sklearn_metrics_calculator.py` |
      | P12 | PQ costs `n × min(m, d) × ⌈log₂ max(centroids, 2)⌉` bits. Its per-component error is unchanged under `np.hstack([X, X])` with 2m subspaces, for d divisible by m | `infrastructure/ml/pq_compression_baseline.py` |
      | P13 | No point on the rate-distortion envelope is dominated by another point of the same method | `domain/model/rate_distortion_point.py` |
      | P14 | Any Unicode text, including `\r\n`, round-trips byte for byte through the lossless codec | `domain/service/data_payload.py`, `infrastructure/visualization/pillow_data_image_codec.py` |
      | P15 | A palette of in-gamut colours more than 2 ΔE apart round-trips exactly through the score renderer | `infrastructure/visualization/pillow_document_image_renderer.py` |

- [ ] The property tests add at most 15 seconds to the gate (the trial's 16 properties added 2.4).
- [ ] No property test leaves the global `random`, `numpy` or `torch` RNG changed. Hypothesis
      seeds and restores the first two; property tests do not call torch.
- [ ] Coverage reaches 100% with the property tests deselected (`-m "not hypothesis"`; Hypothesis's
      pytest plugin marks every `@given` test). Hypothesis draws different data in the tox venv and
      in a `PYTHONPATH=src` run, so a branch reached only by a property could be covered in one and
      not the other (Decision 15).

### Un-mocked integration tests

Each runs offline in seconds, on fixed vectors instead of the sentence-transformers model:

- [ ] **hnswlib.** A real `HNSWClassifier` and a real colour-histogram classifier and retriever,
      over real hnswlib and real POT, with non-palindromic training labels. This covers k above
      the training rows, a k-NN majority that differs from 1-NN, and row-to-label mapping.
- [ ] **matplotlib.** Real Agg rendering to `tmp_path` for every `MatplotlibFigureRenderer`
      method: a class absent from the predictions, one document, identical histograms, more
      than 10 classes and an empty selection. These assert the error raised, or that a non-empty
      PNG was written.
- [ ] **torch.** A real two-epoch training of each of the three mappers on seeded random vectors.
      Training records two checkpoints and leaves every weight finite. `epochs=0`, a NaN cell and
      mismatched labels are rejected.
- [ ] **Training use case.** A real `TrainColorMappingUseCase`, with a real mapper, the real
      Spearman evaluator, an in-memory codebook repository and weights under `tmp_path`. It
      skips a collapsed (NaN-scoring) checkpoint, and the saved weights reload into a mapper that
      maps the same inputs to the same colours. This replaces the check at
      `test_pipeline_integration.py:256`, which passes when `load_weights` does nothing.
- [ ] **API.** `POST /query/palette` through FastAPI's test client, with a real
      `QueryByPaletteUseCase`, a real `WassersteinDistanceCalculator` and a 64-colour grid
      corpus. It pins the exact matches and distances, k above the corpus size, and 422 for every
      non-finite input. Non-finite bodies are sent as raw `content=` with a JSON content type,
      because httpx's `json=` refuses NaN.

### Fault fixes

Each fix starts from a failing test. The trials traced every one against `bin/generate`, and
none changes a committed report, figure or README table (Decision 4).

- [ ] **HNSW k.** `HNSWClassifier` rejects `k < 1` with `ValueError`, as `DocumentColorClassifier`
      does (`document_color_classifier.py:18-19`). It queries `min(k, training rows)` neighbours,
      so a small training set no longer raises `RuntimeError` from hnswlib. The `idx >= 0` filters
      at `hnsw_classifier.py:78`, `embedding_retriever.py:67` and
      `color_histogram_retrieval_core.py:92` guard against a value real hnswlib never returns.
      They are deleted, with the three tests that feed a mocked −1.
- [ ] **Empty votes.** The colour-histogram classifier also rejects `k < 1` at construction.
      `_majority_vote([])` raises instead of returning class 0, which may not even be a training
      label. The four tests that pin the 0 default are replaced: `test_hnsw_classifier.py:161`, and
      `test_color_histogram_classifier.py:321` (a `k=0` classifier), :381 and :442.
- [ ] **Jensen-Shannon NaN.** `JensenShannonDistanceCalculator.compute_distance` still calls
      scipy's `jensenshannon`, under `np.errstate(invalid="ignore")`. It returns 0.0 where scipy
      returns NaN, which happens only when rounding makes the divergence of two near-identical
      histograms slightly negative. That is the batched path's answer (it clips at 0). The
      shrunk counterexample is pinned with `@example`. A test pins that every other result equals
      scipy's bit for bit. The per-pair distance reranks the colour classifier's shortlist in
      committed stages (`rate_distortion`, `authorship`), so the scipy arithmetic is kept:
      reimplementing the divergence would change the last bits of every distance and could
      reorder ties. Only today's NaN results change. None of the 134,940 count-histogram pairs the
      verifier drew gave NaN, because proportional counts divide to identical histograms. That
      no-change verdict is inferred, not measured, and the regeneration check confirms it.
- [ ] **Confusion matrix.** `render_confusion_matrix` passes `labels=range(len(label_names))` to
      `confusion_matrix`, so classes absent from the sample get rows and columns of zeros. Empty
      input, and a true or predicted label outside `[0, len(label_names))`, raise a `ValueError`
      naming the problem. With explicit `labels`, sklearn would otherwise drop such samples
      silently.
- [ ] **t-SNE.** `render_tsne_projection` raises a `ValueError` naming the problem for fewer than
      two documents, for a label outside `label_names`, and when the histograms are identical or
      nearly so: the largest per-bin spread below 10⁻¹². That case segfaults sklearn's Barnes-Hut
      t-SNE today, including histograms that differ by 10⁻⁵⁰. Histograms built from colour
      sequences differ by at least about 1/n², far above the threshold. The guard is explicit:
      switching to `init="random"` would also avoid the crash, but changes the committed
      `documents_color_tsne.png`.
- [ ] **Histograms and signatures.** `render_document_histograms` draws each bar at its colour
      bin, where today it draws bars at their rank under an axis labelled "Color bin", so
      documents using bins {0, 1} and {6, 7} look the same. It raises `ValueError` when no
      document matches `label_names`, where today it raises `ZeroDivisionError`.
      `render_corpus_signatures` raises `ValueError` for empty `label_names` and for a histogram
      whose length differs from the codebook's.
- [ ] **Palette padding.** `render_codebook_palette` draws the cells that pad a non-square
      palette with alpha 0, so the saved figure shows its background there, not black that reads
      as a palette colour.
- [ ] **Epochs.** All three mappers reject `epochs < 1` with `ValueError`. With at least one
      epoch, and the finite-loss check below, the first epoch always improves on an infinite best
      loss, so the structured and supervised mappers always have a best state to restore. Their
      `if best_state is not None` guards become unreachable and are deleted. So are the two tests
      that patched the unit under test to reach them (`test_structured_pytorch_color_mapper.py:150`
      and `test_supervised_pytorch_color_mapper.py:343`). Each training loop starts its best state
      from the initial weights, so its type is never optional.
- [ ] **Labels.** `SupervisedPyTorchColorMapper.train` rejects a label count that differs from the
      embedding count, and any label outside `[0, num_classes)`, with `ValueError`. The test named
      `test_should_validate_label_count_matches_embeddings` is replaced by tests that train.
- [ ] **Non-finite training.** All three mappers reject empty input and non-finite embeddings
      with `ValueError` before training, and raise `ValueError` when an epoch's mean loss is not
      finite. So NaN weights are never saved.
- [ ] **Non-finite colours.** `LabColor.from_unclamped` rejects NaN and ±∞ with `ValueError`,
      instead of turning NaN into (100, 127, 127) through Python's `min` and `max`.
- [ ] **Checkpoint selection.** `TrainColorMappingUseCase` skips checkpoints whose structure score
      is not finite, and raises `ValueError` when no checkpoint scores, or none has a finite score.
      The Spearman evaluator returns NaN for constant input without emitting scipy's
      `ConstantInputWarning`. Today, a collapsed first checkpoint wins `min()` because every
      comparison with NaN is false. `ValidationAccuracyCheckpointSelector` raises `ValueError`
      when there is no checkpoint, where today `max()` raises on an empty sequence.
- [ ] **Document equality.** `ColoredDocument` compares by value (histogram, colour sequence and
      document id) and never raises. Its hash agrees with `==` (Decision 6).
- [ ] **Nearest neighbours.** `CompareDocumentsUseCase.find_nearest_neighbors` excludes the query
      by identity, not by id. So id-less documents are compared with an id-less query, rather
      than all skipped, and a different document that shares the query's id is kept. The
      `compare` CLI passes the query object from the corpus itself, so its results do not change.
      It rejects `k < 1`, which the `compare` CLI's `--k` reaches today.
- [ ] **Empty sentences.** `EncodeDocumentUseCase` raises a `ValueError` naming the document's id
      when its text yields no sentences, instead of a torch shape error with no context.
- [ ] **Empty fits.** `HNSWClassifier.fit`, `EmbeddingRetriever.fit`, the colour retrieval core and
      both compression baselines reject empty input with a `ValueError`, as
      `DocumentColorRetrievalCore` already does.
- [ ] **Clusters.** The structured mapper uses no more k-means clusters than there are distinct
      rows in the array it clusters (the L2-normalised embeddings, where scaled copies coincide),
      as `LearnedColorCodebookFactory` already does.
- [ ] **PQ holdout.** `PQCompressionBaseline` raises `ValueError` when fewer than 5 rows leave no
      holdout, instead of silently scoring in-sample under an out-of-sample label. The in-sample
      fallback branch and the two tests that pin it (`test_pq_compression_baseline.py:85` and
      :93) are deleted.
- [ ] **Palette weights.** `QueryByPaletteUseCase` rejects a non-finite weight with `ValueError`.
      When finite weights overflow on summing, it divides them by their largest magnitude and
      answers as it would for the rescaled weights. `[1e308, 1e308]` gives the same matches as
      `[1, 1]`, and `[-1e308, -1e308]` falls back to the uniform histogram as `[-1, -1]` does
      (Decision 7). Finite requests that do not overflow are answered bit for bit as today.
- [ ] **API.** Every non-finite number in a `POST /query/palette` body gets 422: the JSON tokens
      `NaN`, `Infinity` and `-Infinity`, numbers such as `1e400` that parse to infinity, and the
      quoted strings `"NaN"`, `"inf"` and `"Infinity"`, which Pydantic's lax mode otherwise
      coerces. This holds in `l`, `a`, `b`, `weight` and `k`, at any position in the palette, with
      or without a loaded corpus. The 422 body validates against the snapshot's
      `HTTPValidationError` schema and contains no non-finite JSON token. The OpenAPI document is
      unchanged, byte for byte.

### Weak checks

- [ ] The 40 tests whose only check is an argument-less `assert_called_once()`,
      `assert_called()` or `.called` now check the arguments with `assert_called_once_with`, or
      better, the observable result. For example, the query controller test asserts
      `palette=[(LabColor(10, -100, 100), 3.0)], corpus_docs=ANY, k=3`.
- [ ] Of the 22 tests that check only a call count, those where the count is not itself the
      behaviour under test also check the arguments. The PLAN lists which are which.
- [ ] The 13 tests that assert a constructor-enforced invariant (a `LabColor` in range, a
      histogram summing to 1) assert a value the invariant does not imply. For the mappers'
      `embed_to_lab`, that value is the network's own output for the input, clipped to the Lab
      ranges and computed inline, at `abs=1e-5`.
- [ ] The tests of `domain/repository/test_dataset_repository.py` that assert a mock's own
      configured return value test the port itself instead: it is abstract, and names its three
      methods (`get_samples`, `get_label_names`, `get_num_classes`).
- [ ] Every port double in a test this spec rewrites is `create_autospec(Port, instance=True)`, so
      a change to the port's signature fails the test. A factory parameter's double returns an
      autospecced port.
- [ ] `EncodeTextToImageUseCase` logs only what the `DataImageCodec` port declares. It no longer
      reads the adapter's `cell_size` through `getattr`.
- [ ] Mutation survivors that mutmut reports as real gaps in the scoped modules are killed. They
      include `LabColor` bounds off by one, the `cell_geometry` guards, the payload's page-count
      limit, the placeholder fields of the retrieval and classification results, and every
      `zip(strict=True)` (one mismatched-length test each).

### Gate tests for the test suite

`tests/colors_of_meaning/test_architecture.py` gains AST-based tests. Each is shown to fail on a
planted violation and to pass after the fixes:

- [ ] **Naming.** Every test function's name starts with `test_should_`. The six that do not are
      renamed. A companion test checks that the scan finds the naming test itself, so an empty
      scan cannot pass vacuously.
- [ ] **Placement.** Assertions (`assert`, `assert_that` and mock `assert_*` calls) appear only
      inside test functions. The six tests that hide 31 assertions in helpers are rewritten.
      `pytest.raises` is not counted here, because an arrange helper may use it to swallow an
      expected error (`test_correlation_id.py:58`).
- [ ] **Ceiling.** No test has more than two checks. Each `assert`, each `assert_that` chain, each
      mock `assert_*` call and each `pytest.raises` block counts once (Decision 9). The 17 tests
      whose checks are unrelated are split or parametrised. Three of them (two config tests and
      one HNSW test) become one comparison, and one, a duplicate, is deleted. The 27 whose checks
      read one result are rewritten as one comparison, which is as strong or stronger: for
      example, `assert neighbors == [("doc2", 0.1), ("doc3", 0.3)]`.
- [ ] **Bare calls.** No test's only checks are argument-less `assert_called_once()`,
      `assert_called()` or `.called`.
- [ ] **Seeded randomness.** No test calls numpy's global RNG (`np.random.rand`, `randn`,
      `randint`, `normal`, `choice`, `seed` and the like) except
      `tests/colors_of_meaning/shared/test_determinism.py`. Global seeding is that module's
      subject, so the gate allows it by name. The other 80 draws, in 10 files, use
      `np.random.default_rng(seed)`. The gate matches the `np.random.<name>` attribute chain and
      `from numpy.random import <name>`, so a seeded generator's `rng.normal(...)` is not flagged.
- [ ] The gate scans together take under two seconds (the three prototyped took 0.65 s).

### Test rules in CLAUDE.md and the skills

- [ ] CLAUDE.md's naming rule reads: test names start with `test_should_` and read as a sentence,
      adding `_when_<condition>` where a condition distinguishes the case. The examples are kept,
      and one without a condition is added. It names the gate test that enforces the rule.
- [ ] CLAUDE.md's one-assertion rule names the ceiling and placement gates, and shows related
      checks on one result written as one comparison.
- [ ] CLAUDE.md's focused TDD command becomes one that can pass:
      `tox -- tests/path/test_x.py --cov-fail-under=0`. The text says plain `tox` remains the
      completion gate. Its Common Pitfalls and Success Criteria items match.
- [ ] No current guidance file states the old naming rule or the old focused command. The
      files that state one today are `README.MD:559`, `.specs/ROADMAP.md:81`, the
      `test-generator` skill (:13, :49-67, :480-481, :492), the `plan` skill (:88),
      `.claude/skills/README.md` (:32, :161) and the scaffolder's `existing-feature-example.md`
      (:151). The `test-driven-development` skill gains the focused command in place of its
      `npm test` examples (:118, :173). Historical `.specs/NNN/` records stay as written
      (Decision 10).

### Architecture guards

- [ ] An import-cycle test builds the package's import graph from pytest-archon's collector and
      fails on any cycle (graphlib's `TopologicalSorter`), whether the imports are top-level or
      inside function bodies. It replaces both tautological cycle rules. pytest-archon drops
      self-imports before any check sees them, so the test does not claim to catch one.
- [ ] No infrastructure module imports `colors_of_meaning.interface`, in any sub-package. The
      dataset rule's interface half becomes redundant and is removed.
- [ ] Every domain module transitively reaches only the standard library, numpy, and the domain
      and shared layers. Every application module transitively reaches only those plus the
      application layer. These two rules replace the rules they subsume: the per-package
      framework rules for the grounding report and narrative arc, the interpretability numerics
      rule and the Anthropic confinement rule. The Argon2 rule covers every layer, so it stays and
      checks transitive imports.
- [ ] The rule that every CLI uses an application use case covers all 23 CLIs, found by their
      `run_cli` main guard, where today it lists 15 by name. The 8 it misses each import a use
      case already.
- [ ] `test_should_allow_all_layers_to_import_shared`, whose assertion cannot fail, is removed.
      The five rules duplicated across the two architecture files are kept once.
- [ ] Each new guard is shown to fail on an injected violation and to pass at HEAD. The
      violations are 2- and 3-module cycles, an infrastructure → interface import, fastapi and
      matplotlib in a domain module, and torch in a use case. The injections are recorded in
      [Verification](#verification-of-the-implementation).

### Test environment

- [ ] No test reaches the network. An autouse guard in `tests/conftest.py` fails any socket
      connection to a non-loopback address. The three tests that construct a real
      `NewsgroupsDatasetAdapter` patch `fetch_20newsgroups`.
- [ ] The real-corpus differential tests resolve `documents/` relative to the repository, not the
      working directory, so they run, or skip, the same way wherever pytest starts.
- [ ] A whole-book round trip of the lossless codec runs in CI, over a deterministic book-length
      text with mixed scripts and `\r\n`. The real-book test stays as a local extra.
- [ ] The empty test package
      `tests/colors_of_meaning/interface/api/data_transfer_object/data_transfer_object/` is
      deleted.

### Mutation testing

- [ ] `mutmut>=3.10` is in a new `mutation` dependency group and in `uv.lock` (3.10.0 adds
      libcst, textual, setproctitle, mdit-py-plugins, linkify-it-py and pyyaml-ft).
      `[testenv:mutation]` installs the project, the `testing` extra and the group, and runs
      `mutmut run`, `mutmut export-cicd-stats` and `mutmut results`. Plain `tox` does not run it,
      and neither does any workflow.
- [ ] `[tool.mutmut]` scopes the run to 14 modules: colour conversion, `LabColor`, the codebook,
      coloured documents, the lossless payload and cell geometry, the EMD, Jensen-Shannon and
      cosine distances, the PQ and colour-VQ baselines, the metrics calculator, and the
      palette-query and compression use cases. It uses forkserver isolation, because forked
      children deadlock on torch's threads. It passes the gate's warning flags, disables random
      ordering, and skips the two architecture test modules. Every mutated module imports
      `mutmut.mutation.trampoline`, which the domain and application allowlists would reject, and
      a source-structure test cannot kill a mutant anyway.
- [ ] Logging calls, `raise` messages and string case changes are excluded by configuration, not
      by `# pragma: no mutate` comments, which CLAUDE.md forbids.
- [ ] Mutants are written to `build/mutants`, which git, ruff, semgrep and pytest already ignore.
      xenon's exclude gains `build/*`, so neither mutants nor a stale `build/lib` can fail the
      complexity gate.
- [ ] `tox -e mutation` completes its stats, clean and mutant runs on top of the architecture
      guards. After a run, plain `tox` still passes and `git status` shows nothing new.
- [ ] CLAUDE.md's dependency paragraph says the `mutation` environment adds its group with
      `dependency_groups` (Decision 10).
- [ ] `docs/cli.md` documents the `mutation` environment, and the README's environment table
      lists it. The docs test requires every environment to be documented.
- [ ] The SPEC records the score at HEAD ([84.4%, 1,200 of 1,421](#evidence-mutmut-at-head)) and
      after this spec, by module.
      Each remaining survivor is listed by class: equivalent, numerically negligible, or logging.
      No real gap is left unexplained.

### Dead code

- [ ] `ColoredDocument.compute_variance` and `compute_autocorrelation`, `LabColor.clamp`,
      `shared/lab_utils.scale_to_lab_range` and `interface/api/main.get_global_container` have no
      caller in `src`. They are deleted with their tests, rather than pinned.

### README and docs

- [ ] README.MD:253-255 and `docs/cli.md:429-432` say the score layout's decode is "exact on a
      coarse in-gamut palette". The palette their test uses (`create_uniform_grid(2)`) has no
      in-gamut colour, and the test is exact only because it skips bin 0. Property P15 makes the
      sentence true. If P15 shows otherwise, the sentence is reworded to what is tested.
- [ ] `.specs/ROADMAP.md` gains the spec 047 entry.

### Gate

- [ ] `tox` passes at every commit with 100% branch coverage. No gate is weakened. The two
      `benchmark` timing tests stay in the gate, as spec 043 decided.
- [ ] The suite's wall time grows by at most 30 seconds.

## Hexagonal Layer Impact

### Domain Layer (`src/colors_of_meaning/domain/`)

- `model/lab_color.py`: `from_unclamped` rejects non-finite input; `clamp` deleted.
- `model/colored_document.py`: value equality with a matching hash; the variance and
  autocorrelation helpers deleted.

### Application Layer (`src/colors_of_meaning/application/`)

- `use_case/train_color_mapping_use_case.py`: checkpoint selection skips non-finite scores and
  raises when none is finite.
- `use_case/compare_documents_use_case.py`: the query is excluded by identity; `k` is validated.
- `use_case/encode_document_use_case.py`: a document with no sentences raises a `ValueError`
  that names it.
- `use_case/query_by_palette_use_case.py`: non-finite weights rejected; overflowing weights
  rescaled.
- `use_case/encode_text_to_image_use_case.py`: the audit event drops `cell_size`.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

- `evaluation/hnsw_classifier.py`, `evaluation/color_histogram_classifier.py`,
  `evaluation/color_histogram_retrieval_core.py`, `evaluation/embedding_retriever.py`: k
  validation and clamping, empty-input errors, the dead `>= 0` filters removed.
- `evaluation/structure_preservation_evaluator.py`: constant input returns NaN without a warning.
- `evaluation/validation_accuracy_checkpoint_selector.py`: no checkpoint raises `ValueError`.
- `ml/jensen_shannon_distance_calculator.py`: the per-pair path maps scipy's NaN to 0.
- `ml/pytorch_color_mapper.py`, `ml/supervised_pytorch_color_mapper.py`,
  `ml/structured_pytorch_color_mapper.py`: epoch, label and finiteness validation; the
  unreachable `best_state` guards removed; the structured mapper's cluster count.
- `ml/pq_compression_baseline.py`: the in-sample holdout fallback removed.
- `ml/pq_compression_baseline.py`, `ml/gzip_compression_baseline.py`: empty and too-small input.
- `visualization/matplotlib_figure_renderer.py`: the confusion-matrix labels, histogram bins,
  palette padding and the input validation above.

### Interface Layer (`src/colors_of_meaning/interface/`)

- `api/main.py`: a validation-error handler that keeps non-finite input JSON-safe;
  `get_global_container` deleted.
- `api/data_transfer_object/palette_query_dto.py`: non-finite numbers rejected at validation.

### Shared Layer (`src/colors_of_meaning/shared/`)

- `lab_utils.py`: `scale_to_lab_range` deleted.

### Outside `src/`

- `pyproject.toml`, `uv.lock`: `hypothesis` in `testing`; a `mutation` dependency group;
  `[tool.mutmut]`; `.hypothesis` in `norecursedirs`.
- `tox.ini`: `[testenv:mutation]`; `build/*` in xenon's exclude.
- `.gitignore`: `.hypothesis/`.
- `tests/conftest.py` (new): the Hypothesis profile and the network guard.
- `tests/colors_of_meaning/test_suite_configuration.py` (new): tests of that conftest.
- `tests/colors_of_meaning/test_pipeline_integration.py`: the un-mocked integration tests join
  the un-mocked pipeline tests already there.
- `tests/colors_of_meaning/property_strategies.py` (new): Hypothesis strategies shared by several
  test modules.
- Most of the change is in `tests/`.
- `.claude/CLAUDE.md`, `.claude/skills/test-generator/SKILL.md`,
  `.claude/skills/test-driven-development/SKILL.md`, `.claude/skills/plan/SKILL.md`,
  `.claude/skills/README.md`,
  `.claude/skills/hexagonal-architecture-scaffolder/references/existing-feature-example.md`: the
  reworded rules (Decision 10).
- `README.MD`, `docs/cli.md`, `.specs/ROADMAP.md`.

## API Contracts

`POST /query/palette` keeps its declared responses (200, 422 and 503) and its OpenAPI document.
The committed snapshot is unchanged; the trial compared the full `app.openapi()` document before
and after, byte for byte. What changes is behaviour already declared: a request with any
non-finite number gets the declared 422, where today it gets an undeclared 500. Without a
corpus, such a request now gets 422 before 503.

## CLI Impact

No arguments change. Inputs that crash today with a library error, or succeed silently with a
wrong result, now fail with a `ValueError` that names the problem. Examples are `compare --k 0`,
a one-document t-SNE in `visualize`, `train --epochs 0`, and an infinite weight in `query`.

## Dependency Injection

No container change.

## Observability

No new log events. The audit event of `EncodeTextToImageUseCase` loses its `cell_size` field.

## Evidence: the 45 surviving mutations

Each mutation was applied alone to a private copy of `main` (9d5f9c9) and survived the whole
suite. That suite gave 2,571 passed and 4 skipped, the same as CI, which also lacks the
git-ignored corpus. The 26 newly found survivors were re-run with tox's own pytest flags
(`--random-order`, branch coverage, `--cov-fail-under=100`), and coverage still reached 100% each
time. The oracle column gives the check that kills each one. Every oracle was verified to pass at
HEAD and fail under its mutation.

| # | Mutation | Location | Killing oracle |
|---|---|---|---|
| 1 | White point D65 → E, both directions | `shared/lab_utils.py:16-18,44-46` | red reference; grey a\*, b\* ≈ 0 |
| 2 | Gamma 2.4 → 2.2, both directions | `lab_utils.py:78,85` | grey 128 → L\* 53.5850, and back |
| 3 | a and b swapped, both directions | `lab_utils.py:29-30,41-42` | red reference, and back |
| 4 | a × 0.9, forward only | `lab_utils.py:29` | red reference; P1 round trip |
| 5 | `_lab_f` threshold δ³ → δ² | `lab_utils.py:90` | (40, 40, 40) → L\* 16.1144 |
| 6 | `_lab_f_inv` slope 3δ² → 3δ | `lab_utils.py:101` | (5, 0, 0) → (17, 17, 17) |
| 7 | Companding threshold 0.04045 → 0.4045 | `lab_utils.py:75` | (100, 100, 100) → L\* 42.3746 |
| 8 | ΔE ignores b | `lab_utils.py:71` | ΔE = 13 for a 3-4-12 difference |
| 9 | ΔE returns the squared distance | `lab_utils.py:71` | ΔE = √600; colour-VQ distortion for a known offset |
| 10 | `LabColor` drops one of three single bounds (L ≥ 0, a ≥ −128, b ≤ 127) | `domain/model/lab_color.py:12,14,16` | six-case boundary table |
| 11 | Uniform grid's a axis starts at −127 | `domain/model/color_codebook.py:55` | grid colours 0, 1, 16, 256 and 4095 |
| 12 | Quantisation picks the L1-nearest colour | `color_codebook.py:40` | palette [(50, 12, 0), (50, 7, 7)] quantises (50, 0, 0) to 1 |
| 13 | `get_color` loses its lower bound | `color_codebook.py:45` | `get_color(-1)` raises |
| 14 | `from_color_sequence` loses its lower bound | `domain/model/colored_document.py:68` | bin −1 raises |
| 15 | `compute_autocorrelation` returns a constant | `colored_document.py:57` | dead code, deleted |
| 16 | Dominance needs better on both axes | `domain/model/rate_distortion_point.py:33` | (6, 2) dominates (6, 4); P13 |
| 17 | Palette query ignores weights and bins | `application/use_case/query_by_palette_use_case.py:53-54` | histogram [0.75, 0.25, 0, …] on the 8-colour grid; P7 |
| 18 | Zero-weight fallback puts all mass in bin 0 | `query_by_palette_use_case.py:59-60` | every bin 1/num_bins |
| 19 | Colour-VQ reconstruction returns the input colour (distortion 0) | `compress_document_use_case.py:42` | mean ΔE of known off-grid colours equals their offset; P8 |
| 20 | Colour-VQ code bits use floor | `compress_document_use_case.py:48` | 10 colours on a 1,000-colour grid cost 100 bits |
| 21 | Bits per token use floor division | `rate_distortion_sweep_use_case.py:98` | 25 bits over 2 sentences gives 12.5 |
| 22 | Controller swaps a/b, drops weight and k | `interface/api/controller/query_controller.py:58,63` | `assert_called_once_with(palette=[(LabColor(10, -100, 100), 3.0)], corpus_docs=ANY, k=3)`; the un-mocked API test |
| 23 | Structured loss keeps only the hue term | `infrastructure/ml/structured_pytorch_color_mapper.py:235` | loss 136.12242 for a known prediction and target |
| 24 | Jensen-Shannon doubled on both paths | `ml/jensen_shannon_distance_calculator.py:94,118` | JS([1, 0], [0, 1]) = √ln 2 on both paths |
| 25 | Jensen-Shannon default smoothing 1e-8 → 1e-3 | `jensen_shannon_distance_calculator.py:79` | default JS([1, 0], [0, 1]) = 0.8325544945 |
| 26 | Sinkhorn regularisation 0 runs Sinkhorn | `ml/wasserstein_distance_calculator.py:31` | reg 0 equals the exact EMD, √5 |
| 27 | TF-IDF always predicts class 0 | `evaluation/tfidf_classifier.py:41` | separable corpus predicts [0, 1] |
| 28 | TF-IDF training labels misaligned | `tfidf_classifier.py:27` | same oracle |
| 29 | TF-IDF default `max_features` 5000 → 500 | `tfidf_classifier.py:12` | the published baseline's settings are pinned |
| 30 | HNSW vote collapses to 1-NN | `evaluation/hnsw_classifier.py:78` | real hnswlib, k = 3, majority differs from 1-NN |
| 31 | HNSW rows get reversed ids | `hnsw_classifier.py:52` | real hnswlib, non-palindromic labels |
| 32 | Colour index rows get reversed ids | `evaluation/color_histogram_retrieval_core.py:63` | real hnswlib, two labelled histograms |
| 33 | Colour shortlist ignores k | `color_histogram_retrieval_core.py:87` | `rank(k=4)` with two candidates returns 4 |
| 34 | Colour vote ties go to the farthest neighbour | `evaluation/color_histogram_classifier.py:53` | a tied vote predicts the nearest neighbour's label |
| 35 | Macro F1 → micro | `evaluation/sklearn_metrics_calculator.py:17` | [0, 0, 0, 1] against [0, 0, 0, 0] gives 3/7 |
| 36 | NDCG@k ignores k | `sklearn_metrics_calculator.py:126` | {2: 0.0, 3: 0.5} for relevance at rank 3 |
| 37 | Spearman subsample misaligns pairs | `evaluation/structure_preservation_evaluator.py:64` | a perfectly inverse sample stays at −1 |
| 38 | PQ distortion not divided by dimension | `ml/pq_compression_baseline.py:46` | P12 column duplication |
| 39 | PQ bits use the requested subspace count | `pq_compression_baseline.py:50` | 10 × 8 × 2 = 160 bits for m = 20, d = 8 |
| 40 | PQ bits per code use floor | `pq_compression_baseline.py:48` | 200 centroids cost 8 bits per code |
| 41 | PQ drops the remainder dimensions | `pq_compression_baseline.py:70` | error > 0 when only the last columns vary |
| 42 | gzip reports bytes as bits | `ml/gzip_compression_baseline.py:18` | `8 × len(gzip.compress(raw))` |
| 43 | Learned codebook fits on a/b-swapped points | `ml/learned_color_codebook_factory.py:36` | each asymmetric centre has a palette colour within 1 ΔE |
| 44 | PCA control refits on its input | `evaluation/pca_projection_control.py:75` | a row's colour does not depend on its batch-mates |
| 45 | Data palette hue constant | `visualization/pillow_data_image_codec.py:33` | 256 distinct palette entries |

Rows 10, 17 and 22 each cover several faults. Each part was also shown to survive on its own:
the three single bounds, the weights and the bins, and the a/b swap, the weight and the k.
Seventeen other mutations were already killed. Among them are recall@k ignoring k (since spec
044's chance-floor relation test), `lab_to_rgb` returning BGR, MRR averaged over the queries
with a hit only, and a disabled payload CRC. The Hypothesis trial's own probes, argmin → argmax
in quantisation and a squared-Euclidean EMD ground cost, were also killed already.

The harnesses, logs and candidate oracle files are under
`/tmp/claude-1000/s/357483404498/scratchpad/spec047/investigation/`: `mutants/`,
`extra-mutants/`, `verify-new-mutants/` and `verify-original-mutants/`. The scratchpad can be
cleared on reboot, so this table is the durable record.

## Evidence: mutmut at HEAD

`tox -e mutation`, with the configuration this spec commits, run on a copy of 9d5f9c9 with three
children (396 s):

| Module | Mutants | Killed | Survived | Score |
|---|---|---|---|---|
| `shared/lab_utils` | 332 | 262 | 70 | 78.9% |
| `domain/model/lab_color` | 73 | 66 | 7 | 90.4% |
| `domain/model/color_codebook` | 106 | 97 | 9 | 91.5% |
| `domain/model/colored_document` | 83 | 60 | 23 | 72.3% |
| `domain/service/data_payload` | 96 | 93 | 3 | 96.9% |
| `domain/service/cell_geometry` | 63 | 53 | 10 | 84.1% |
| `infrastructure/ml/wasserstein_distance_calculator` | 83 | 70 | 13 | 84.3% |
| `infrastructure/ml/jensen_shannon_distance_calculator` | 229 | 199 | 30 | 86.9% |
| `infrastructure/ml/cosine_histogram_distance_calculator` | 18 | 15 | 3 | 83.3% |
| `infrastructure/ml/pq_compression_baseline` | 117 | 98 | 19 | 83.8% |
| `infrastructure/ml/color_vq_compression_baseline` | 8 | 7 | 1 | 87.5% |
| `infrastructure/evaluation/sklearn_metrics_calculator` | 145 | 122 | 23 | 84.1% |
| `application/use_case/query_by_palette_use_case` | 37 | 28 | 9 | 75.7% |
| `application/use_case/compress_document_use_case` | 31 | 30 | 1 | 96.8% |
| **Total** | **1,421** | **1,200** | **221** | **84.4%** |

A second run gave 220 survivors. The PQ mutant `_holdout_squared_error__mutmut_31` is killed or
not depending on an unseeded `np.random.randn` in `test_pq_compression_baseline.py:30-37` (146 of
300 seeds kill it), which is why tests move to seeded generators (Decision 12).

The trial classified the 221 survivors:

| Class | Count |
|---|---|
| Real gaps in the tests | 126 |
| Dead code | 13 |
| `zip(strict=True)` without a mismatched-length test | 9 |
| Equivalent | 52 |
| Numerically negligible | 16 |
| Logging leftovers that the exclusion patterns miss | 5 |

Leaving the equivalent, negligible and logging survivors out of the denominator gives an
effective score of 89.0% (1,200 of 1,348). Adding the trial's
Hypothesis properties killed 53 more; `lab_utils` fell from 70 survivors to 21.

## Out of Scope (recorded follow-ups)

- **A tie-inclusive validation selector (NEW-12).** `ValidationAccuracyCheckpointSelector` breaks
  ties at the k-th neighbour by index order. At the committed documents projector, 128 of 150
  validation rows tie across the cut, and HEAD's rule puts 51 of 150 predictions on one early
  label. A tie-inclusive rule changes 105 of the 150 predictions, so `--retrain` and
  `--refresh-scaling` (about 7 hours) would produce a different projector, scaling manifest and
  documents figures (Decision 4).
- **The classifiers' documented tie rule.** "A tie goes to the label met first"
  (`reports/eval_results.md:11`, `reports/documents_authorship.md:57`). Changing it moves the
  default run's tables.
- **Class colours beyond 10 classes (NEW-4).** `render_tsne_projection` samples `tab10`, so classes
  share colours above 10. README.MD:259-260 documents this for the authorship gallery, and a fix
  changes the committed `documents_color_tsne.png`.
- **Autospec for every double.** This spec autospecs the port doubles in the tests it rewrites.
  About 900 other unspecced `Mock()`s and 841 `patch()` calls without `autospec` remain. At HEAD
  none of their calls violates a port's signature.
- **Range- and type-only checks outside the rewritten tests.** The investigation found up to 193
  science-area tests whose every check is a range, a type, a length or truthiness.
- **Relatedness of two-check tests.** The ceiling sees count, not meaning. 107 tests have exactly
  two checks and were not classified.
- **`_when_` in existing names.** 1,313 test names lack it. They are renamed only when this spec
  rewrites the test for another reason (Decision 8).
- **Self-referential checks (W5, W6).** The contract-conformance tests validate success bodies
  against the DTO the route serialises with, and some tests compute their expected value through
  the same library call as the code. The OpenAPI snapshot catches field drift, and the reference
  values here replace the self-referential checks that matter most.
- **Mutation testing in CI, and beyond the 14 modules.** The torch mappers and renderers are left
  out because each mutant needs seconds of training or drawing. mutmut cannot mutate decorated
  functions, so `_palette_coordinates`, `num_bins` and `membership` stay outside its view.
- **`shared` importing `domain`.** Nothing forbids or allows the direction. It is recorded, not
  ruled on.
- **The API test that creates `artifacts/codebooks`** in the working tree.
- **assertpy in the seven `domain/model` test files** that use plain `assert` only. CLAUDE.md asks
  for assertpy in base-entity tests. This spec converts only the tests it rewrites.
- **The `hexagonal-architecture-scaffolder` templates** (an earlier owner decision, still open).
  This spec changes only the one sentence in its `existing-feature-example.md` that states the
  naming rule.

## Decisions

1. **Hypothesis, with one deterministic profile** (owner, 2026-12-24). The profile is
   derandomised and is loaded unconditionally by `tests/conftest.py`. That gives the VM, the
   builder image and CI the same cases, and a failing case can be replayed from its printed blob.
   Two other approaches were tried and rejected:
   - Hypothesis's own `ci` profile: tox 4 hides `CI`, but Hypothesis detects CI through tox's
     `__TOX_ENVIRONMENT_VARIABLE_ORIGINAL_CI`, so the selected profile would depend on how tox was
     started.
   - A profile chosen per test with `@settings`: per-test settings drift.
2. **Reference values come from outside the code.** They are computed from the standards by
   separate scripts, match two independent computations, and are written as literals. The
   project's convention is kept and named: D65 2° white 95.047 / 100 / 108.883, Lindbloom's
   7-decimal matrix and no chromatic adaptation. CSS Color 4's D50 `lab()` gives different values
   and is not used.
3. **Mutation testing is opt-in and scoped** (owner, 2026-12-24). mutmut 3.10 runs about 1,400
   mutants in 6.5 minutes on the VM with three children, and `mutmut run` exits 0 whatever
   survives, so it cannot gate a PR. Its forked children deadlock on torch's threads, so
   forkserver isolation is configured. The 14 modules are the numeric code whose mutants run in
   milliseconds.
4. **Fault fixes stop where committed output would change** (owner, 2026-12-24). The API trial
   traced every fix against `bin/generate`. Only the tie-inclusive selector would change a
   committed file, and only on `--retrain` or `--refresh-scaling`, so it is deferred. The t-SNE
   fix uses an explicit guard, because `init="random"` would also avoid the crash but changes
   the committed `documents_color_tsne.png`.
5. **HNSW clamps k; k below 1 raises.** The colour retrieval core already shortlists
   `min(max(num_candidates, k), training rows)` and returns what it has. HNSW does the same
   instead of raising, so the two classifiers behave alike on small training sets. A k below 1
   is a programming error, and `DocumentColorClassifier` already rejects it.
6. **`ColoredDocument` compares by value.** It is a frozen value object, so `==` compares the
   histogram (`numpy.array_equal`), the colour sequence and the id, and returns `NotImplemented`
   for other types. The hash is computed from the id and the histogram's values as a tuple of
   floats, so equal documents hash equal: Python hashes −0.0 and 0.0 alike, and a valid
   histogram has no NaN. The class declares `eq=False` and defines both methods itself. Two
   alternatives were rejected. The generated `__eq__` compares field tuples, so it compares the
   arrays with `==` and raises on their truth value. That is today's fault. Identity equality
   (`eq=False` with no `__eq__`) is not what a value object promises, and tests could not compare
   documents directly.
7. **Overflowing palette weights are rescaled, not rejected.** Weights are relative shares, so
   `[1e308, 1e308]` means the same as `[1, 1]`, and the use case answers it so for the API and
   the `query` CLI alike. It divides by the largest magnitude, not the largest weight. The CLI
   accepts negative weights, and dividing by a negative maximum would flip their signs. Then
   `[-1e308, -1e308]` would be answered as a real palette, while `[-1, -1]` falls back to the
   uniform histogram. A non-finite weight is invalid input: the API answers 422 and the use
   case raises `ValueError`. Rejecting an overflowing sum in the DTO was tried and dropped. It
   makes the API and the CLI disagree. It also misses sums that Python adds without overflow and
   numpy's pairwise sum overflows: the trial found such a case, which still answered 500.
8. **The naming gate checks the prefix only** (owner, 2026-12-24). `test_should_` is checkable
   and has six exceptions. `_when_` is not checkable: whether a condition distinguishes the case
   is a judgement, and renaming 1,313 tests would churn history without adding information.
   Tests that this spec writes or rewrites add `_when_` where a condition distinguishes the case.
9. **Two checks per test at most, and assertions only inside tests.** Whether two assertions are
   related is a question of meaning. A heuristic that flags checks on different variables missed
   3 of 44 labelled cases and flagged correct tests, so it was rejected. A ceiling of two is
   exact and matches CLAUDE.md's own CORRECT example (a shape and a range). It forces the 27
   same-result tests to be rewritten as one comparison, and the trial showed each rewrite is as
   strong or stronger. The placement rule closes the loophole of hiding assertions in helpers.
   Each `assert`, each `assert_that` chain, each mock `assert_*` call and each `pytest.raises`
   block counts once. This goes beyond the owner's "split the unrelated ones"; the owner approved
   it on 2026-12-24.
10. **The `.claude/` files** that state the naming rule or the focused command are changed, with
    the owner's approval:
    - `.claude/CLAUDE.md`. It also gets the assertion gates, and one sentence on how the
      `mutation` environment installs its group (:505-506 says every non-build environment
      installs through `extras`).
    - The `test-generator` skill. Its "exactly ONE assertion" (:28, :491) and "ALWAYS use
      `assert_that`" (:503) contradict CLAUDE.md's ML exception and plain-assert allowance, so
      they are brought into line in the same edit.
    - The `plan` skill and `.claude/skills/README.md`, including the latter's "exactly ONE
      assertion" (:231).
    - One sentence of the scaffolder's `existing-feature-example.md`.
    - The `test-driven-development` skill states no old rule. Its focused-run examples are
      TypeScript (`npm test path/to/test.test.ts`), and they become the tox command.

    The rest of the scaffolder skill and the test-generator's `test-examples-from-codebase.md`
    keep their wording. The first is the open scaffolder decision, and the second holds examples
    only. Nothing else in `.claude/` changes.
11. **Port doubles are autospecced only in rewritten tests.** `create_autospec(Port,
    instance=True)` makes a port signature change fail the test. Migrating all ~900 doubles
    would rewrite most of the suite for a risk that has caused no failure at HEAD.
12. **Seeded generators replace numpy's global RNG in tests.** One PQ mutant's fate depended on
    an unseeded `np.random.randn` (killed in 146 of 300 seeds), so the mutation score was not
    reproducible. Each test creates `np.random.default_rng(seed)`, and a gate test keeps the
    global functions out of every test module except the determinism tests, whose subject is
    global seeding. Seeding makes the PQ mutant's fate fixed, not killed: task 16 kills or
    classifies it.
13. **Dead code is deleted, not pinned.** `compute_variance`, `compute_autocorrelation`,
    `LabColor.clamp`, `scale_to_lab_range` and `get_global_container` have no caller in `src`.
    Pinning them would add tests for behaviour nothing uses, and one of the 45 surviving
    mutations was in this code. `create_app()` builds its own container, so
    `get_global_container` (spec 014) is vestigial.
14. **A validation-error handler that keeps the response JSON-safe.** FastAPI's default handler
    echoes the rejected input, and Starlette refuses to serialise NaN or infinity, which turns
    the 422 into a 500. The handler re-encodes the error list through `json.dumps` and
    `json.loads(..., parse_constant=str)`, so the client's own token (`"NaN"`, `"Infinity"`) comes
    back as a string. A recursive sanitiser was tried and failed xenon's grade A. The error
    schema's `input` is untyped, so the OpenAPI document does not change.
15. **Property tests cannot carry coverage.** Hypothesis can draw different data under
    `PYTHONPATH=src` and in the installed tox venv, so the suite must reach 100% with the property
    tests deselected. Hypothesis's plugin marks every `@given` test `hypothesis`, so
    `-m "not hypothesis"` selects the rest without a naming convention. Matching class names with
    `-k` was rejected: it is case-insensitive, and would also drop the configuration tests whose
    names mention "properties" files.
16. **Transitive allowlists over per-package denylists.** A rule that names what a layer may reach
    cannot miss a new framework. pytest-archon's `recurse_imports` gives the closure, so an
    indirect import through a helper module is caught too.

## Open Questions

None. On 2026-12-24 the owner approved the SPEC and PLAN, the `.claude/` edits of Decision 10,
the two-check ceiling (Decision 9) and rescaling overflowing weights (Decision 7).

## Verification of the implementation

The implementation was verified on the development VM (aarch64, 8 CPUs) on 2026-12-24 and
2026-12-25, with the tox environment from `uv.lock` and the CI toolchain (tox 4.71.1, tox-uv
1.40.1, uv 0.14.0). Commit 2 was written by hand. Commits 3-11 were built in three parallel lanes
from commit 2 (3, 4 and 9; 5-8; 10 and 11). One agent implemented each commit test first. A second
reviewed it adversarially, re-running every oracle against the parent or under its mutation in a
private copy. A third applied the confirmed findings. The commits were then stacked in plan order
with `git apply --3way`. Two files needed a hand merge: the `lab_utils` import of
`property_strategies.py` (commit 8), and the import blocks and appended classes of
`test_pipeline_integration.py` (commit 9). Commits 12 and 13 were built the same way on the stack.

- **Gate after every commit.** Each commit, and `main` for comparison, was checked out into a
  clean worktree without `artifacts/` and `documents/`, as in CI, and passed the full `tox` gate
  with every static gate green and coverage at 100.00%, 4 skipped each:

  | Commit | Passed | | Commit | Passed |
  |---|---|---|---|---|
  | `main` | 2,571 | | 8 | 2,784 |
  | 1 | 2,571 | | 9 | 2,974 |
  | 2 | 2,580 | | 10 | 2,996 |
  | 3 | 2,625 | | 11 | 3,026 |
  | 4 | 2,661 | | 12 | 3,034 |
  | 5 | 2,687 | | 13 | 3,082 |
  | 6 | 2,717 | | 14 | 3,082 |
  | 7 | 2,750 | | | |

  These are the commits as they stand, gated again after the whole-branch review's fixes went
  into commits 2, 6, 7, 8 and 10 (the Review bullet below).
- **Coverage without the properties.** On the final code, in a copy without `artifacts/` and
  `documents/`, `-m "not hypothesis" --random-order` with branch coverage gives 3,047 passed,
  4 skipped and 35 deselected, at 100.00% (8,230 statements, 1,260 branches). `-m ""` gives 3,082
  passed and 4 skipped. Earlier, commit 12 in a CI-like copy (2,996 passed, 4 skipped) and the
  stacked commit 11 with the local corpus present (2,992 passed; 3,026 with the properties) also
  reached 100% without the properties. Both runs predate the dead-store deletion commit 5 gained
  while stacking, and commit 11's also predates commit 5's `threadpoolctl` declaration.
- **The 45 surviving mutations.** At `main` each survived the whole suite
  ([Evidence](#evidence-the-45-surviving-mutations)). On the final code each fails at least one
  test. Row 15 is killed by deletion: `compute_autocorrelation` and `compute_variance` are gone from
  `src` and `tests`. The other 44 rows make 55 mutants, counting the separate parts of rows 10, 17
  and 22 and row 10's three other single bounds. Each was applied alone, by exact-text
  replacement, to one of four private copies of every tracked file. The unmutated copies passed
  3,078 with 4 skipped; these runs came before the branch review below, whose test changes touch
  none of the tests recorded as killing a row. Each mutant ran the whole suite with `-m ""` and `-W error`, without `-x`
  and with bytecode writing off. Every copy matched the worktree's `src` before and after every
  mutant. Failing tests per row:
  - 1: 14; 2: 7; 3: 9; 4: 10; 5: 5; 6: 2; 7: 4; 8: 6; 9: 7.
  - 10: 3. Dropping its three bounds one at a time fails 1 test each; dropping L ≤ 100, a ≤ 127
    or b ≥ −128 instead fails 2 each.
  - 11: 5; 12: 3; 13: 1; 14: 1; 16: 5.
  - 17: 16. The weights alone fail 14 and the bins alone 11.
  - 18: 5; 19: 3; 20: 2; 21: 1.
  - 22: 4, and 4 each for the a/b swap, the weight and the k alone.
  - 23: 1; 24: 6; 25: 2; 26-28: 1 each; 29: 2; 30: 2; 31: 3; 32: 3; 33-38: 1 each; 39: 2;
    40: 2; 41-45: 1 each.

  Three rows were adapted to code changed since 9d5f9c9. Row 17's weights part replaces
  `weight / weight_scale` with `1.0`, because the overflow rescale was added. Row 24's pair half
  doubles the non-NaN branch of `return 0.0 if math.isnan(distance) else distance`. Row 30 becomes
  `neighbor_indices[:1]`, because the `idx >= 0` filter is gone. Every other row's edit is the
  9d5f9c9 text; only line numbers moved. Row 38 is the only row whose sole killer is a property
  test (P12's column duplication), which runs derandomised and catches the fault on any
  non-trivial draw. Rows 30-33 each fail an un-mocked real-hnswlib test, and row 22 fails the
  un-mocked palette-query tests as well as the controller's call check.
- **`tox -e mutation`.** mutmut 3.10.0. Commit 12's run and the final column's full run used the
  committed `[tool.mutmut]`, 3 children, `OMP_NUM_THREADS=1` and `ulimit -c 0`; the final
  column's two incremental passes used 4 children. The `main` column is the trial's run
  ([Evidence](#evidence-mutmut-at-head)), on 3 children with core dumps on and no thread setting,
  under a configuration without the two architecture `--ignore` entries. Each cell is mutants /
  killed / survived, then the score, killed ÷ mutants:

  | Module | `main` (9d5f9c9) | Commit 12 | Final |
  |---|---|---|---|
  | `shared/lab_utils` | 332 / 262 / 70, 78.9% | 301 / 293 / 8, 97.3% | 301 / 300 / 1, 99.7% |
  | `domain/model/lab_color` | 73 / 66 / 7, 90.4% | 73 / 73 / 0, 100% | 73 / 73 / 0, 100% |
  | `domain/model/color_codebook` | 106 / 97 / 9, 91.5% | 106 / 97 / 9, 91.5% | 106 / 101 / 5, 95.3% |
  | `domain/model/colored_document` | 83 / 60 / 23, 72.3% | 56 / 48 / 8, 85.7% | 56 / 53 / 3, 94.6% |
  | `domain/service/data_payload` | 96 / 93 / 3, 96.9% | 96 / 93 / 3, 96.9% | 96 / 96 / 0, 100% |
  | `domain/service/cell_geometry` | 63 / 53 / 10, 84.1% | 63 / 53 / 10, 84.1% | 63 / 62 / 1, 98.4% |
  | `infrastructure/ml/wasserstein_distance_calculator` | 83 / 70 / 13, 84.3% | 83 / 73 / 9 + 1 segfault, 88.0% | 83 / 79 / 3 + 1 segfault, 95.2% |
  | `infrastructure/ml/jensen_shannon_distance_calculator` | 229 / 199 / 30, 86.9% | 235 / 209 / 26, 88.9% | 235 / 216 / 19, 91.9% |
  | `infrastructure/ml/cosine_histogram_distance_calculator` | 18 / 15 / 3, 83.3% | 18 / 15 / 3, 83.3% | 18 / 18 / 0, 100% |
  | `infrastructure/ml/pq_compression_baseline` | 117 / 98 / 19, 83.8% | 117 / 108 / 9, 92.3% | 117 / 113 / 4, 96.6% |
  | `infrastructure/ml/color_vq_compression_baseline` | 8 / 7 / 1, 87.5% | 8 / 7 / 1, 87.5% | 7 / 7 / 0, 100% |
  | `infrastructure/evaluation/sklearn_metrics_calculator` | 145 / 122 / 23, 84.1% | 145 / 126 / 19, 86.9% | 145 / 142 / 3, 97.9% |
  | `application/use_case/query_by_palette_use_case` | 37 / 28 / 9, 75.7% | 65 / 59 / 6, 90.8% | 65 / 61 / 4, 93.8% |
  | `application/use_case/compress_document_use_case` | 31 / 30 / 1, 96.8% | 31 / 31 / 0, 100% | 31 / 31 / 0, 100% |
  | **Total** | **1,421 / 1,200 / 221, 84.4%** | **1,397 / 1,285 / 111 + 1 segfault, 92.0%** | **1,396 / 1,352 / 43 + 1 segfault, 96.8%** |

  - **The segfault.** `_used_colours_and_mass` mutant 2 (`np.flatnonzero(None)`) crashes inside
    POT. mutmut 3.10 reports it as `segfault`, apart from `killed`. The `main` column, from the
    trial, counted it as killed. Counted as detected, commit 12 scores 92.1% and the final code
    96.9%. There were no timeouts and no suspicious or untested mutants.
  - **Mutant counts follow `src`.** The dead code went (lab_utils 332 → 301, colored_document
    83 → 56). The Jensen-Shannon NaN fix added mutants (229 → 235). The finite-weight check and the
    overflow rescale took query_by_palette from 37 to 65, so its scores are not like for like.
    Commit 5 deleted colour-VQ's unread `self.codebook` store (8 → 7).
  - **How each column was measured.** Commit 12's column is the first full `tox -e mutation` run
    (429 s; an unchanged re-run takes 37 s). It ran before commit 5 gained the store's deletion
    while stacking, so its colour-VQ row and totals include the store. Commit 13 changes no
    colour-VQ test, so on commit 12 as committed that row would read 7 / 7 / 0. The final column
    is a full run after the kills (387 s), then two incremental `mutmut run` passes after the
    review fixes (776 and 318 mutants re-tested), then a run of the colour-VQ module alone on the
    final tree (7 mutants, 7 killed). It is not one uninterrupted run. The PQ mutant whose fate
    depended on the unseeded draw (`_holdout_squared_error` 31) is killed.
  - **Every survivor is classified.** Leaving the 43 survivors out, 1,353 of 1,353 mutants are
    detected (1,352 killed, plus the segfault), against 1,200 of 1,348 (89.0%) at `main`.
    Equivalence is judged over the inputs the type annotations admit, which mypy strict checks
    at every `src` caller: histograms are `NDArray[np.float64]` and Lab coordinates `float`.
    - **Equivalent (40).**
      - `lab_utils._lab_f_inv` 5 (`t > δ` → `>=`): at t = δ both branches give the same double,
        0.008856451679035631.
      - `ColorCodebook._nearest_palette_indices` 11 and 13 (argmin dtype): `argmin` returns
        `intp`, which is int64 on every 64-bit target.
      - `ColorCodebook.quantize_batch` 7 and 9 (query dtype): Python floats default to float64.
        Only Decimal or long-double coordinates, outside the annotation, would differ.
      - `ColorCodebook.quantize_batch` 11 (`reshape(-2, 3)`): numpy 2.4.6 treats any negative size
        as the inferred dimension, without a warning.
      - `ColoredDocument.from_color_sequence` 4 and 6 (`np.zeros` dtype): float64 is the default.
      - `ColoredDocument.from_color_sequence` 13 (`+= 2.0`): doubling every count and the total is
        exact, and the normalisation cancels it bit for bit.
      - `cell_geometry._edges` 6 (one extra edge): the tilers never read it.
      - Wasserstein `_used_colours_and_mass` 4 and `_ground_cost_between` 3 and 5 (dtype): the
        values are float64 already.
      - Jensen-Shannon, 15 dtype mutants: `_support_sizes` 2 and 4,
        `_squared_distance_contribution` 25 and 27, `_add_reference_only_contribution` 18, 20 and
        21, `_query_support_contribution` 12 and 14, `compute_distance_matrix` 5, 7, 17 and 19,
        and `gather_smoothed` 3 and 5. Float64 in gives float64 out. A float32 histogram, which
        `ColoredDocument` accepts at runtime outside its annotation, moves `gather_smoothed`'s
        distances by at most 5.5 × 10⁻⁸.
      - Jensen-Shannon `compute_distance_matrix` 25 and 27 (chunk step and stop): rows are
        independent, so only time and memory change.
      - Jensen-Shannon `_build_expander` 9 and 11 (shape dropped): every valid histogram has a
        non-zero bin, so the inferred shape is the same.
      - PQ `_fit_kmeans` 13 (`n_init=1` dropped): from scikit-learn 1.4, `"auto"` means 1 for
        k-means++, and the centres are bit-identical.
      - Metrics `_single_query_ndcg` 4 (relevance 2.0): NDCG is unchanged when every relevance
        scales alike.
      - Metrics `calculate_classification_metrics` 14 and 16 (`zero_division`): in scikit-learn
        1.9.1, labels inferred from the data never give a zero denominator. This was checked
        exhaustively for lengths 1-5 over 3 classes.
      - Palette query `_accumulate_weights` 3 and 5 and `_palette_to_document` 31 and 33 (dtype):
        `np.zeros` and `np.ones` default to float64.
    - **Numerically negligible (3).** All three are PQ k-means tuning.
      - `_fit_kmeans` 14 (the batch-size default of 1,024) and 20 (batch 257): identical up to
        256 training rows, which covers every unit test and
        `reports/documents_rate_distortion.md`. At the 800 rows of `reports/rate_distortion.md`,
        14 changes the distortion by 3.5 × 10⁻⁴ to 6.6 × 10⁻³ relative and 20 by at most
        1.5 × 10⁻³. The seed-to-seed spread there is 1.6 × 10⁻³ to 7.4 × 10⁻³.
      - `_fit_kmeans` 15 (`n_init=2`): at most 5.8 × 10⁻³ relative at 160 rows and 1.7 × 10⁻³
        at 800, inside the seed-to-seed spread of up to 2.4 × 10⁻².
    - **Logging (0).**
  - **The trial's classes were wrong in places** ([Evidence](#evidence-mutmut-at-head)):
    - Six of the eight `lab_utils` boundary and clamp survivors it called equivalent are real.
      The two sRGB segments differ by about 7 × 10⁻⁷ relative at the 0.04045 and 0.0031308
      thresholds, which IEC 61966-2-1 makes inclusive. The a\*/b\* clamps are reachable with
      channel values above 255, which `rgb_to_lab`'s signature accepts. All six are killed.
    - `_lab_f`'s `>=` mutant differs by 1 ULP at the knot. A portable test kills it:
      `_lab_f((6/29)**3) == 6/29` exactly, because the original takes the linear branch there. On
      a platform whose `pow` returned exactly 6/29, the mutant would survive and the test would
      still pass.
    - `from_color_sequence`'s `-= 1.0` is not equivalent: empty bins become −0.0. It is killed.
    - Dropping `method="sinkhorn_log"` is not negligible. At regularisation 0.1 the standard
      kernel underflows, and the distance becomes 0.0 or an error. It is killed.
    - Cosine's `hist * sum` is not negligible: it overflows once smoothing reaches about 10⁷⁷. It
      is killed.
    - The Jensen-Shannon background-term mutants are not negligible, because smoothing is a
      constructor argument. At smoothing 0.5/16 they exceed the batch-against-pairs bound 98 to
      228 times. They are killed.
    - `zero_division` is equivalent in scikit-learn 1.9.1, not a real gap.
    - The nine `zip(strict=True)` survivors are each killed by one mismatched-length test: six in
      the metrics calculator, and three in Jensen-Shannon through its private
      `_smoothed_support_values`.
  - **The environment.** The stats, clean, forced-fail and mutant phases all ran. A planted
    failing test stops the stats run with exit 1, before the clean run the PLAN names. A test that
    fails only outside the stats run stops the clean run, also with exit 1. In `build/mutants`,
    `test_architecture.py` fails both layer allowlists on the trampoline import, so its `--ignore`
    is needed. `tox -l` lists only `default`. After a run, `git ls-files --others
    --exclude-standard` is empty. ruff, ruff format and xenon pass with `build/mutants` present,
    and a planted grade-B module there fails xenon without the new exclude and passes with it.
- **Architecture guards.** The guard and gate injections ran in fresh private copies, 111 runs in
  all. Unchanged, the two architecture files pass 54 tests (46 at `main`). Each violation below
  fails its guard. The old rules passed the cycles, the first two infrastructure imports, fastapi
  in `lab_color.py`, torch in a use case directly or through `shared`, argon2 in the root package
  and the `visualize_lossless` case.
  - **Cycles.** 2- and 3-module cycles, top-level or only in function bodies, in domain and in
    infrastructure, each fail the cycle test. A self-import passes, because pytest-archon drops
    self-imports, as the criterion says.
  - **Infrastructure → interface.** These fail: `gzip_compression_baseline.py` importing
    `interface.cli.entry_point`, an in-memory persistence function importing a DTO, and
    `infrastructure/__init__.py` importing the interface package. A dataset module importing
    `interface.cli.train`, which the removed half of the dataset rule guarded, fails three tests.
  - **Domain allowlist.** These fail: fastapi in `lab_color.py`, matplotlib through a new domain
    helper, fastapi through a shared helper, torch under `if TYPE_CHECKING`, and the bare
    application package.
  - **Application allowlist.** torch fails in `evaluate_use_case.py`, and when reached through a
    domain or a shared module.
  - **The four removed rules.** Each violation they guarded fails an allowlist when re-injected:
    yaml in the grounding report, ot in the narrative arc, scipy in the interpretability
    evaluator, and anthropic in domain and in application.
  - **Parent packages.** pytest-archon's graph has no edge to the parent packages Python runs
    implicitly, so torch imported by `colors_of_meaning/__init__.py` or `shared/__init__.py` at
    first passed both allowlists. `_reachable` now adds each module's parent package, and both
    injections fail. A permanent test over a synthetic import map fails if that modelling goes.
  - **Argon2.** argon2 fails behind a shared helper, as a from-import in the interface, and in the
    root `__init__.py`.
  - **CLIs.** The rule finds the 23 CLIs by their `run_cli` guard. `visualize_lossless.py`
    dropping its use case fails it; it is one of the 8 the old list missed. A planted CLI with a
    `run_cli` guard and no use case fails 3 tests. Read transitively, the rule could not fail for
    nine CLIs, `train` and `eval` among them, that reach a use case through infrastructure. It now
    checks direct imports, and `train.py` with both use-case imports replaced fails it.
- **Gate tests.** Each gate fails on its planted violations, and a clean planted module passes:
  - **Naming.** A top-level `test_foo`, a `test_foo` method in a Test class, and
    `async def test_foo`.
  - **Placement.** `assert` in a module helper, `assert_that` in a Test-class helper, `assert True`
    in a conftest fixture, a mock `assert_called_once_with` in a non-test helper module,
    `np.testing.assert_allclose` in a helper, and an `assert_that` chain returned or assigned.
  - **Ceiling.** Three checks mixing `assert`, `assert_that`, mock `assert_*` and a
    `pytest.raises` block; three `raises` blocks; and two asserts with the call form
    `pytest.raises(E, f)`, alone or assigned. Two checks pass, and an assertpy `.raises()` chain
    counts once.
  - **Bare calls.** A test whose only check is `assert_called_once()`, `assert m.called`,
    `m.called is True`, `m.called == True` or `assert_that(m.called).is_true()`. `assert not
    m.called` and a call checked with an argument pass.
  - **Seeded randomness.** These fail: `np.random.rand`, `from numpy.random import normal`,
    `standard_normal`, `sample`, `exponential`, `dirichlet`, `get_state` and `RandomState(0)`. So
    do an aliased `numpy.random` module, `from numpy import random`, an unseeded `default_rng()`,
    a draw in a conftest helper, and a draw in a `test_determinism.py` outside `shared/`. These
    pass: `default_rng(0)`, `rng.normal`, `random.Random(0).shuffle` and a `Generator` annotation.
  - **Companions.** Pointed at an empty directory, the five gates pass vacuously and both
    companions fail. The naming scan no longer finds the naming gate itself, and the RNG scan
    without its exemption no longer finds the determinism tests' two draws.
  - **Detectors.** Blinding any detector, raising the ceiling to 3, loosening the prefix to
    `test_`, or skipping Test classes or non-test modules each fails a permanent planted-suite
    test.
  - **The suite.** On the final code the scans read 191 files, 160 test modules and 2,722 test
    functions, exactly pytest's collection (2,676 at commit 12). At commit 12 they agreed with the
    rules checker used while rewriting: 0 problems, down from 201 at commit 2 (80 global draws, 44
    over the ceiling, 40 bare calls, 31 hidden assertions, 6 names).
- **Scan time.** From cold caches the five scans take 0.45 s without coverage and 0.90-0.94 s
  under coverage. Inside the full `--cov --random-order` run, the seven gate and companion tests
  take 1.13 s together. No test asserts the two-second budget. A 2.0 s assertion failed at 2.07 s
  before parses and walks were cached. The existing uuid AST scan takes about three times as long
  on `ubuntu-latest` as on the VM (0.63 s against 0.20 s), so PR CI may take about 3 s; that is
  not measured.
- **Network guard.** With `SCIKIT_LEARN_DATA` pointed at an empty directory, the three 20
  Newsgroups tests failed before their patch, with `RuntimeError: tests must not reach the
  network: (<address>, 443)`. With `fetch_20newsgroups` patched they pass. Six tests in
  `test_suite_configuration.py` pin the guard: a public address, `connect_ex` to one and a host
  name are refused, the refused socket is closed, and loopback and `localhost` connect.
- **Hypothesis header.** In tox, from commit 2's gate on, the header reads
  `hypothesis profile 'colors_of_meaning' -> database=None, deadline=None, print_blob=True,
  derandomize=True, suppress_health_check=(HealthCheck.too_slow,)`. In the builder image, CI's `./bin/test` (ansible-lint, shellcheck, then `tox`) on the final tree printed the same header and passed, 3,082 passed and 4 skipped in 71.2 s. That run used the image already on the development VM's Docker daemon, the arm64 `colors-of-meaning-builder:latest` built on 2026-12-15, without pulling; CI's PR gate runs `tox` on amd64 `ubuntu-latest`.
- **Wall time.** Measured on the quiet VM, with `bin/generate` paused, each in a clean worktree,
  the pytest phase of `tox` took 34.0 s, 33.7 s and 34.3 s at `main` (three runs), 32.5 s at
  commit 2, 50.3 s at commit 8 (before the whole-branch review's fixes) and 56.9 s on the final
  code. The suite grows by about 23 s, inside the 30-second budget, and the whole gate from
  75.9 s to 100.7 s. Without coverage, the 35 property tests take 9.9 s together and the other
  tests 24.8 s. The slowest single test is the lossless codec's Unicode round-trip property
  (2.6 s under load); the two `benchmark` timing tests, kept in the gate, take about 1.9 s each.
- **Regeneration.** `./bin/generate` ran every stage but the opt-in book, in a worktree of commit 13 before the whole-branch review (whose only `src` change is a guard no `bin/generate` caller reaches), with the local `artifacts/` and `documents/` copied in, over about three and a half hours. Every committed report and figure came out byte-identical except the known churn: `reports/eval_results.md` differs only in its seconds column, and seven PNGs are pixel-identical but stamped matplotlib 3.11.2 instead of 3.11.1. One more line differs, and not because of this spec: `reports/documents_rate_distortion.md` records scikit-learn 1.9.1, the version `main`'s lock already pins, where the committed copy says 1.9.0. The git-ignored lossless pages of all 133 books, their gallery's pixels and the *A Christmas Carol* round trip also matched. Earlier, commit 8 re-rendered the three committed documents
  figures (t-SNE, signatures and the A4 gallery) with the fixed renderer, and each was
  pixel-identical to `reports/figures`.
- **Tests that can fail.** Every new oracle failed at its parent, or under a mutation, before it
  was relied on.
  - **Commits 3-7.** Commit 3's reference values and properties kill rows 1-14 and 16 and planted
    mutants, and its fault tests fail at the parent. Commit 4's 7 checkpoint tests, 9 palette
    rows and the compare, encode and audit tests fail at the parent, and 18 extra mutants are
    killed. Commit 5 kills rows 24-26 and 38-43 and 14 extra probes. Commit 6's 13 fault tests
    fail at the parent, its oracles kill rows 27-37 and 44, and its weak-check rewrites kill 23
    probe mutations. Commit 7's validation tests fail at the parent, and it kills row 23.
  - **Commits 8-11.** Commit 8's 20 new checks fail at the parent, and all 35 of its hand
    mutations are killed. 98 of commit 9's 144 non-finite rows and all 24 of its DTO cases fail
    at the parent. Commit 10's oracles fail under all 56 CLI-source mutations, 46 of which the old
    test files passed, and under all 25 second-round mutations and port probes. Commit 11's
    oracles fail under 26 mutations, 18 of which the old checks passed.
  - **Exhaustive checks.** P1 holds for all 16,777,216 sRGB colours. Over all 256 greys the
    largest chroma is 1.795 × 10⁻⁵, and L\* rises strictly, by at least 0.274.
  - **Regression rows.** The rows below are correct at `main` and kept beside a fault they
    resemble. The criterion asks the PLAN to name each regression row; these are not in it, so
    they are named here. Each was shown failing under a mutation instead, except P9's two
    tolerance-edge palettes, which fail under a tighter tolerance (errors of 2.97 × 10⁻⁹ and
    3.81 × 10⁻⁶).
    - Commit 4: the bit-for-bit property for finite weights that do not overflow, the zero and
      negative uniform-fallback rows, and the skip-the-query row.
    - Commit 5: P10's zero for an equal copy, the scipy bit-equality property, and P9's two
      tolerance-edge palettes.
    - Commit 6: the tie rule, under which a tied vote goes to the label met first.
    - Commit 8: the 12-class t-SNE, t-SNE on histograms 10⁻⁶ apart, a valid signature PNG, P14,
      the 600 kB book, and the trailing page-white limitation. The book is the only test that
      catches a 16-bit payload length field.
    - Commit 9: the 46 quoted-value rows, the 2 overflow rows and the 6 default-handler rows.
    - Commit 10: the oracles for the 10 CLI mutations the old test files already caught.
    - Commit 13: macro F1 is exactly 0 when no prediction is correct.
- **Statements above that the implementation corrects.**
  - **Clusters.** The count is of exactly equal rows of the L2-normalised float32 embeddings. Scaled
    copies coincide only for power-of-two factors: a factor of 3, 5, 7 or 10 leaves rows about one
    ULP apart, so they count as distinct, and k-means can still warn about too few distinct
    clusters. The regression fixture uses factors 2, 4, 0.5 and 8. Committed runs are not
    affected: sentence-transformers embeddings are already unit-norm, and every committed run
    has thousands of distinct rows against at most 16 clusters.
  - **Jensen-Shannon.** On the pinned one-ULP pair the batched path returns 5.27 × 10⁻⁹, not 0,
    while the pair path now returns 0.0. So the Overview's "where the batched path returns 0" and
    the fault fix's "That is the batched path's answer (it clips at 0)" hold only within the
    divergence's rounding. P10's "the batched matrix equals the pairwise distances" is tested on
    squared distances within 2 × 64 ε (2.8 × 10⁻¹⁴). The measured worst case is 2.5 ε.
  - **P11.** MRR is asserted equal to an independently computed mean of first-hit reciprocal
    ranks, at abs 10⁻¹², which implies the [0, 1] bound. NDCG@k keeps the bound, with a 10⁻¹³
    rounding margin.
  - **P15.** As written, P15 is false. The decoder trims trailing cells that match the page
    background, so a score ending in page white (255, 255, 255) loses those cells: palette
    [white] with sequence [0] decodes to []. The derandomised 100 examples never draw it. P15 now
    covers scores that do not end in page white; 4,000 random examples with white and near-white
    palettes also held. A parametrised test pins the limitation, and README.MD and `docs/cli.md`
    state it.
  - **Dead code.** The list gains `ColorVqCompressionBaseline`'s `self.codebook = codebook`, a
    store nothing reads; commit 5 deletes it (Decision 13). The colour retrieval core loses two
    guards the fault fixes do not name: `if not candidate_indices: return []` in `rank`, and
    `if effective_candidates <= 0: return []`. Both became unreachable once `fit([])` raises.
    Calling the core's `rank` before `fit` now raises `AttributeError` instead of returning [],
    and no public path does that.
  - **Reference values.** The ΔE tests use abs 10⁻¹², not 10⁻³, and the full literal
    √600 = 24.49489742783178. The 10-decimal 24.4948974278 is 3.2 × 10⁻¹¹ off.
  - **Palette weights.** The accumulation runs under `np.errstate(over="ignore",
    invalid="ignore")`, not `over` alone. Opposite-sign overflowing weights make numpy's pairwise
    total inf + −inf = NaN, which warns as invalid. The NaN total is rescaled like an overflow and
    falls back to the uniform histogram, and a test pins it.
  - **Outside `src/`.** The `testing` extra also declares `threadpoolctl`, already locked as a
    scikit-learn dependency; the lock gains only the requirement line. The PQ property tests run
    k-means on one OpenMP thread: 0.91 s and 0.45 s, against 8.3 s and 3.7 s with eight threads on
    the loaded VM. `[testenv:mutation]` also passes `OMP_NUM_THREADS`, which tox 4 does not pass by
    default.
  - **API.** The 422 guarantee covers `l`, `a`, `b`, `weight` and `k`. A non-finite number in an
    unknown field is ignored, as at `main`.
  - **mutmut at HEAD.** The [Evidence](#evidence-mutmut-at-head) run did not use the configuration
    this spec commits: the two architecture `--ignore` entries came later, with commit 13. In the
    trial's mutants copy the architecture tests passed (46 tests), because `main`'s rules did not
    reject the trampoline import. That run also had core dumps on and no `OMP_NUM_THREADS`.
- **Deviations from the PLAN.**
  - Commit 3 rewrote the dataset-port tests, which task 12 gives to commit 11, because the lanes
    gave every domain test to commit 3. Commit 11 carries the identical file and deletes the
    unused `mock_dataset_repository` fixture.
  - `test_pipeline_integration.py` no longer "uses no mocks". `TestRealHnswlib` doubles the
    `ColorMapper` port with `create_autospec`, while hnswlib, POT, the codebook, the EMD calculator
    and the encode use case are real.
  - The un-mocked API criterion is met in two places. `TestRealPaletteQuery` mounts the production
    controller factory on a plain `FastAPI()`, over the real use cases and EMD. The 422 table,
    `TestNonFiniteRequestConformance`, runs `create_app()` with only the codebook and corpus
    loaders patched.
  - `epochs=0`, NaN cells and mismatched labels are rejected in the three mapper test files, with
    real torch, and not repeated in `TestRealTraining`.
  - The seeded-randomness gate is an allowlist of seeded constructors (`default_rng`, `Generator`,
    `SeedSequence`, the bit generators), not task 14's 11-name denylist. It therefore also flags
    a seeded legacy `RandomState(0)`. The ceiling counts the call form of `pytest.raises`, and
    placement also counts assertions in `return` and assignment statements. Both gates count any
    call whose name starts with `assert_`, such as `np.testing.assert_allclose`, where the
    criteria name mock `assert_*` calls. Test-named functions
    count as tests only in `test_*.py` modules. None of this adds a flag on the suite.
  - The planted-violation checks and the empty-directory companion are permanent `tmp_path`
    tests, not only scratch plants.
  - Two real-Agg checks read matplotlib's artists rather than pixels: the 3×3 confusion matrix,
    and the bars at bins {6, 7}. Autoscaling draws bars at bins {0, 1} and {6, 7} alike, apart
    from the tick labels.
  - Concrete use cases whose calls the CLI tests assert are patched with `autospec=True`, which
    extends Decision 11 beyond ports.
- **Found while implementing.**
  - **The API at `main`.** Every bare non-finite token answered 500, except an `Infinity` or
    `1e400` weight without a corpus, which answered 503. Quoted `"inf"` and `"Infinity"` weights
    answered 500 with a corpus and 503 without. Of the 46 rows that already answered 422, 40 now
    report `finite_number` instead of a bound error, and the 6 quoted-k rows are byte-identical.
    The OpenAPI document is byte-identical in both corpus modes. All 144 422 bodies validate
    against the live `HTTPValidationError` schema and carry no non-finite token. Six finite
    invalid requests answer byte for byte as FastAPI's default handler.
  - **The t-SNE crash.** At `main`, a subprocess rendering identical histograms, or histograms
    10⁻³⁰ apart, exits 139. With the guard it prints `ValueError`.
  - **The corpus path.** Run from another directory, `main`'s differential tests skipped their 3
    corpus cases although the corpus was present.
  - **Stale bytecode.** A mutant of the same size, restored within the same second, could reuse a
    stale `.pyc` and give a false result. Every hand-run mutation disables bytecode writing.
  - **Hypothesis's cache.** Hypothesis 6.177 recreates `.hypothesis/constants/` on every run,
    even with `database=None`. The directory is git-ignored and in `norecursedirs`.
  - **The vote tie rule.** The colour and HNSW tie tests asserted `in [0, 1]`, which cannot fail.
    They now pin "the label met first" (`[1, 0]` → 1), the rule the committed tables document.
- **Review.**
  - **Commits 3-11.** The adversarial reviews raised 54 findings: 2 blocking, 15 important and 37
    minor. 47 were applied (some as a record only), through 54 changes, and 7 were rejected or
    deferred with reasons. The blocking two
    were port doubles left unspecced in commit 10's shared CLI helpers, and commit 11's dataset
    file conflicting with commit 3's. Important findings included:
    - P3's subnormal tolerance and P9's single-colour tolerance never exercised, now pinned by
      `@example`;
    - `ColoredDocument`'s equality tests letting through a hash that splits −0.0 from 0.0 and an
      equality within `allclose`;
    - an overflow rescale by the wrong magnitude, which a mixed-magnitudes row now kills;
    - MRR checked only against its constructor-enforced bound;
    - the structured mapper's best-epoch restore untested;
    - a NaN-only loss check that let ±∞ through;
    - the 422 body left unpinned.
  - **Commit 12.** The review raised 8 findings: 3 important and 5 minor. All were applied except
    one part, flagging a plain `import numpy.random`, which would flag seeded use. The important
    three:
    - the transitive CLI rule could not fail for nine CLIs;
    - the RNG denylist missed `standard_normal`, `sample`, `dirichlet`, `get_state` and others;
    - nothing proved the scans walked Test classes, which hold 96% of the tests.
  - **Commit 13.** The review raised 9 findings: 2 important and 7 minor. The important two were
    the three Jensen-Shannon `zip(strict=True)` survivors left alive, and new tests leaning on
    `ColoredDocument`'s unintended ±1.1 × 10⁻⁵ band. All were applied except two `src` options
    left to the owner. Deleting the dead store was done in commit 5 while stacking. `rtol=0` is a
    follow-up.
  - **Commit 14.** The review raised 8 findings: 2 important and 6 minor. All were applied. One
    applied finding reverted an edit to `test-generator/SKILL.md:108` that went beyond Decision
    10's approval; that line is a follow-up below.
  - **The whole branch.** A final review read the combined diff from `main` along five lines:
    the source changes, portability to CI's amd64 runner, test soundness, how the stacked lanes
    fit together, and the documentation. Each line had an adversarial verifier. It raised 15
    findings, all minor; 14 were confirmed and 1 refuted. The fixes went into the commits they
    belong to:
    - commit 2 drops the `embedding_arrays` strategy, which no test used;
    - commit 6's mocked HNSW fixtures now tell a majority vote from a nearest-neighbour vote
      (both the 1-NN and the first-label mutants now fail them), and a test pins a finite
      Spearman score for distances that differ only in the sixth significant digit, which an
      `allclose` constant check survived;
    - commit 7's two best-epoch tests script the epoch losses around the real training, where
      the position of the lowest loss used to come from the dropout stream (7 and 2 of 40
      other streams put it on the first or last epoch), and the torch-RNG fixture is defined once in
      `tests/colors_of_meaning/conftest.py` instead of four times;
    - commit 8 rejects `samples_per_class` below 1 with its own message, where the empty
      selection blamed the labels and a negative value silently trimmed each class;
    - commit 10 splits an encode test that checked loading under a name about saving.

    Each fix was shown failing under its mutation. The rest are recorded here: the Clusters
    correction above, the ROADMAP's mutation-score convention, this review's bookkeeping, and
    the follow-ups below. The refuted finding was that commits 4 and 11 pin some use-case
    behaviour in two files; it is redundancy, not a defect.
- **Follow-ups for the owner** (out of scope, not fixed):
  - `SentenceEmbeddingAdapter._split_into_sentences` ends with a dead `[s for s in result if s]`
    filter, so `test_should_filter_empty_sentences` cannot fail. Delete both together.
  - `SynestheticConfig.from_yaml` does not coerce types: PyYAML reads `1e-6` (no dot) as a string.
    The committed configs write `1.0e-8`, so no committed run is affected.
  - `EncodeDocumentUseCase.execute_per_embedding` still sends an empty batch to the mapper; the
    no-sentences check covers `execute` only.
  - On the validation-error path, a `text/plain` body with invalid UTF-8, or a lone surrogate such
    as `"\ud800"` in a string field, still answers an undeclared 500, as at `main`. The new
    handler is the natural place for the fix.
  - `ColoredDocument` calls `np.isclose(sum, 1.0, atol=1e-6)` and keeps numpy's default
    `rtol=1e-5`, so it accepts sums within about ±1.1 × 10⁻⁵. Two boundary tests now pin that
    band. Either it is the contract, or `rtol=0` becomes a fault fix and those tests are
    re-derived around 10⁻⁶.
  - `pyproject.toml` gives scikit-learn no lower bound, although the equivalence of PQ's
    `_fit_kmeans` mutant 13 needs 1.4 or later; only `uv.lock` (1.9.1) guarantees it.
  - `test_should_use_application_use_case_in_controller` is still transitive. Both controllers
    import their use case directly, so it could check direct imports, as the CLI rule now does.
  - The allowlists make several kept rules redundant: domain-layer independence, the
    structure-metric, sklearn, hnswlib and ot domain rules, domain configuration isolation, and the
    evaluate-grounding boundaries. They could be pruned.
  - The gates do not see dynamic imports, a rebound `r = np.random`, `getattr(np.random, ...)`,
    `default_rng(None)`, the standard library's `random`,
    `assert_that(m.called).is_equal_to(True)`, checks of `call_count` alone, or a call-form
    `pytest.raises` nested in another expression.
  - Changing the palette's `imshow` interpolation from `nearest` to `bilinear` still survives.
  - The fixtures, `TestTrainEncodePipeline` and `TestRateDistortionSweepPipeline` in
    `test_pipeline_integration.py` train mappers outside `fork_rng`. The mapper constructors also
    seed numpy's global RNG, which `fork_rng` does not isolate.
  - mypy does not check `tests/`. Run on them, it flags `_normalised` in `property_strategies.py`
    (no-any-return), `colors = []` in `test_color_codebook.py`, and two `.tolist()` returns in
    `test_query_by_palette_use_case.py`.
  - `test_should_create_openapi_json_file` writes `build/openapi.json` into the working
    directory.
  - `.claude/` guidance that Decision 10 does not cover, left as written (lines on the final
    code):
    - CLAUDE.md does not state the seeded-randomness gate
      (`test_should_draw_only_from_seeded_generators_when_scanning_test_modules`). Its natural
      place is "Mocking and Test Isolation".
    - `test-generator/SKILL.md:108` still says bare `assert` statements are FORBIDDEN, the same
      contradiction of CLAUDE.md's plain-assert allowance that Decision 10 fixed at its Common
      Mistakes item. Its :314-315 shows `mock_repository.read.assert_called_once()` as "Verify
      call with any arguments", which the bare-call gate rejects as a test's only check, and :89
      says "(ONE assertion only)".
    - `plan/SKILL.md:87` asks for "One assertion per test, using assertpy (`assert_that`)",
      without the ML plain-assert allowance.
    - `test-driven-development/SKILL.md:304` and :320 still show `$ npm test` transcripts.
    - `test-generator/references/test-examples-from-codebase.md:194-199` labels a test CORRECT
      whose only check is `mock_repository.create.assert_called_once()`, which the bare-call gate
      rejects.
    - No guidance states the property-test rules this spec adopts: settings come only from the
      `tests/conftest.py` profile, with no per-test `@settings` (Decision 1), strategies live in
      `tests/colors_of_meaning/property_strategies.py`, and the suite reaches 100% coverage with
      the properties deselected (Decision 15). CLAUDE.md's Testing Requirements is their natural
      place.
  - The structured mapper's cluster count treats non-power-of-two scaled copies as distinct
    (see Clusters above). Counting directions within a tolerance would close it.
