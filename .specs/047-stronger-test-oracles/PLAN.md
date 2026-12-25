# Plan: Stronger test oracles

## Prerequisite

None. The branch `047-stronger-test-oracles` starts from `main` at 9d5f9c9. The working tree's
one-line edit to `.specs/046-logging-contracts-multi-arch/SPEC.md` is commit 1. Snapshots are
built from `HEAD` plus explicitly named paths, never `git add -A`.

## Implementation Strategy

Fourteen commits, inside out. Each passes the full `tox` gate on its own, in a clean worktree
without `artifacts/` and `documents/` (as in CI), with the gate tools CI installs (tox 4.71.1,
tox-uv 1.40.1, uv 0.14.0):

1. Spec 046's after-merge record.
2. Hypothesis, the profile and the network guard, so later commits can use them. This commit
   also patches the three tests that download 20 Newsgroups, and carries this SPEC and PLAN.
3. Domain and shared colour code: reference values, properties, two fault fixes, dead code.
4. Application use cases.
5. Distances and compression baselines.
6. Evaluation: classifiers, retrievers, metrics, checkpoint selection, real hnswlib.
7. Training: the three mappers, real two-epoch training, the real training use case.
8. Visualisation: real Agg rendering, the renderer fixes, the codec properties.
9. The API: the 422 fix and the un-mocked API test.
10. The CLI tests' weak checks.
11. The remaining weak checks, outside the layers above.
12. The gate tests for the suite and the architecture guards. They come after every rewrite, so
    they pass when they land.
13. The mutation environment, and the tests that kill the survivors it reports.
14. Docs, the approved `.claude/` edits and the SPEC's verification section.

Within each commit, every behaviour change starts from a test that fails at the commit's parent.
Every new oracle is shown failing, at the parent or under its mutation, before it is trusted.
Every test written or rewritten is named `test_should_<behaviour>`, with `_when_<condition>`
where a condition distinguishes the case. It has at most two checks, and its port doubles are
`create_autospec(Port, instance=True)`.

Existing files are edited wherever possible. The un-mocked tests join
`tests/colors_of_meaning/test_pipeline_integration.py`, which already uses no mocks. Three new
files are needed:

| New file | Why it cannot be an edit |
|---|---|
| `tests/conftest.py` | The profile must load before Hypothesis's plugin prints its header, which only a root conftest does (Decision 1). The network guard must cover every test |
| `tests/colors_of_meaning/test_suite_configuration.py` | Tests of the root conftest: the profile and the network guard. No existing module tests the suite's own configuration |
| `tests/colors_of_meaning/property_strategies.py` | Hypothesis strategies shared by modules in four layers. Duplicating them would let them drift |

`tests/colors_of_meaning/interface/api/data_transfer_object/data_transfer_object/` is deleted.

## Layer Changes

### Domain Layer (`src/colors_of_meaning/domain/`)

- `model/lab_color.py`
  - `from_unclamped` checks `math.isfinite` on each component, and raises `ValueError` naming
    the first that is not finite.
  - `clamp` is deleted.
- `model/colored_document.py`
  - `@dataclass(frozen=True, eq=False)`.
  - `__eq__` returns `NotImplemented` for other types. Otherwise it compares
    `np.array_equal(histogram)`, the colour sequence and the id.
  - `__hash__` is `hash((document_id, tuple(histogram.tolist())))`.
  - `compute_variance` and `compute_autocorrelation` are deleted.

### Application Layer (`src/colors_of_meaning/application/`)

- `use_case/train_color_mapping_use_case.py`
  - Selection keeps only checkpoints with `math.isfinite(score)`, then takes `min`.
  - If no checkpoint is scored, or none of the scores is finite, it raises `ValueError` naming
    which.
- `use_case/compare_documents_use_case.py`
  - `find_nearest_neighbors` skips `candidate is query`.
  - `k < 1` raises `ValueError`.
- `use_case/encode_document_use_case.py`: an empty embedding batch raises
  `ValueError(f"document {document_id!r} has no sentences")` before the mapper is called.
- `use_case/query_by_palette_use_case.py`
  - A non-finite weight raises `ValueError`.
  - `_accumulate_weights(palette, weight_scale)` sums each weight divided by the scale.
  - `_palette_to_document` accumulates under `np.errstate(over="ignore")`. If the sum overflows,
    it accumulates again with `weight_scale=max(abs(weight) for weight in weights)`, so negative
    CLI weights keep their signs and still reach the uniform fallback.
  - Finite sums that do not overflow keep `weight_scale=1.0`, so they are bit-identical.
- `use_case/encode_text_to_image_use_case.py`: the audit event drops `cell_size` and the
  `getattr`.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

- `evaluation/hnsw_classifier.py`
  - `k < 1` raises in `__init__`.
  - `fit([])` raises.
  - `knn_query(k=min(self.k, self.training_size))`.
  - `_majority_vote([])` raises.
  - The `idx >= 0` filter is deleted.
- `evaluation/color_histogram_classifier.py`
  - `k < 1` raises in `__init__`.
  - `_majority_vote([])` raises.
- `evaluation/color_histogram_retrieval_core.py`
  - `fit([])` raises.
  - The `i >= 0` filter is deleted.
- `evaluation/embedding_retriever.py`
  - `fit([])` raises.
  - The `>= 0` filter is deleted.
- `evaluation/structure_preservation_evaluator.py`: constant input on either side returns
  `float("nan")` before `spearmanr` is called, so scipy emits no `ConstantInputWarning`.
- `evaluation/validation_accuracy_checkpoint_selector.py`: no checkpoint raises `ValueError`.
- `ml/jensen_shannon_distance_calculator.py`: `compute_distance` calls `jensenshannon` under
  `np.errstate(invalid="ignore")` and returns 0.0 when the result is NaN. Every other result is
  scipy's, bit for bit, because the per-pair distance reranks shortlists in committed stages.
- `ml/pytorch_color_mapper.py`, `ml/supervised_pytorch_color_mapper.py`,
  `ml/structured_pytorch_color_mapper.py`
  - One shared validation runs before training. It rejects `epochs < 1`, empty input and
    non-finite embeddings. The supervised mapper also rejects a label count that differs from
    the embeddings and labels outside `[0, num_classes)`.
  - A non-finite epoch mean loss raises `ValueError`.
  - The structured and supervised training loops start `best_state` from the initial weights,
    so it is a `dict`, never `None`. Their `if best_state is not None` guards are deleted: with
    at least one epoch and a finite loss, the first epoch always replaces it.
  - The structured mapper uses `min(self.num_clusters, len(np.unique(normalized, axis=0)))`
    k-means clusters, counted on the L2-normalised array that k-means receives.
  - The shared validation lives in one module-level function in `pytorch_color_mapper.py`,
    which the other two import, so it is written once.
- `ml/pq_compression_baseline.py`
  - Empty input raises.
  - Fewer than 5 rows raise, naming the holdout. The `holdout_size == 0` in-sample fallback in
    `_train_holdout_split` is deleted.
- `ml/gzip_compression_baseline.py`: empty input raises.
- `visualization/matplotlib_figure_renderer.py`
  - `confusion_matrix(..., labels=range(len(label_names)))`.
  - Empty inputs raise.
  - One label check, shared by the confusion matrix and t-SNE, raises for any label outside
    `[0, len(label_names))`.
  - t-SNE validation: fewer than 2 documents, or `np.ptp(histograms, axis=0).max() < 1e-12`,
    each raise. Barnes-Hut segfaults for spreads of 1e-30 and below, and runs for 1e-20 and
    above.
  - Histogram bars are drawn at their bin indices.
  - Signature validation.
  - Palette padding uses RGBA with alpha 0. `_save_figure` keeps its opaque background, so the
    saved padding shows the figure's white background.
  - Each check is a small helper, so every function stays grade A.

### Interface Layer (`src/colors_of_meaning/interface/`)

- `api/data_transfer_object/palette_query_dto.py`: `model_config = ConfigDict(allow_inf_nan=False)`
  on `PaletteColorDTO`.
- `api/main.py`
  - `with_non_finite_numbers_as_strings(payload)` is
    `json.loads(json.dumps(payload), parse_constant=str)`.
  - The async `finite_request_validation_exception_handler` is registered through
    `FastAPI(exception_handlers=...)`.
  - `get_global_container` and `_global_container` are deleted.

### Shared Layer (`src/colors_of_meaning/shared/`)

- `lab_utils.py`: `scale_to_lab_range` is deleted.

### Outside `src/`

- **`pyproject.toml`**
  - `hypothesis>=6.177` in `testing`.
  - `[dependency-groups] mutation = ["mutmut>=3.10"]`.
  - `[tool.mutmut]`.
  - `.hypothesis` in `norecursedirs`.
- **`uv.lock`**: regenerated with the gate's uv 0.14 (`.../uv014/tools/tox/bin/uv lock`).
- **`tox.ini`**
  - `[testenv:mutation]`.
  - `build/*` in xenon's `--exclude`.
- **`.gitignore`**: `.hypothesis/`.
- **Docs**
  - `README.MD`: the Development table, :253-255 and :559.
  - `docs/cli.md`: a `mutation` section and :429-432.
  - `.specs/ROADMAP.md`: :81 and the spec 047 entry.
- **`.claude/` (owner approval, Decision 10)**
  - `CLAUDE.md`.
  - `skills/test-generator/SKILL.md`, `skills/test-driven-development/SKILL.md`,
    `skills/plan/SKILL.md` and `skills/README.md`.
  - `skills/hexagonal-architecture-scaffolder/references/existing-feature-example.md:151`.

## Dependency Injection

No container change. The removed `get_global_container` was never registered; `create_app()`
builds its own container.

## Commits

| # | Subject | Contents |
|---|---|---|
| 1 | `docs(spec): record main's first multi-arch publish` | `.specs/046-logging-contracts-multi-arch/SPEC.md` |
| 2 | `build(test): add Hypothesis, one deterministic profile and a network guard` | `pyproject.toml`, `uv.lock`, `.gitignore`, `tests/conftest.py`, `test_suite_configuration.py`, `property_strategies.py`, the three Newsgroups patches, this SPEC and PLAN |
| 3 | `fix(colour): pin colour conversion to reference values and reject non-finite colours` | tasks 3-4 |
| 4 | `fix(use-cases): validate k, ids, sentences and weights, and skip NaN checkpoints` | task 5 |
| 5 | `fix(distances): never return NaN for near-identical histograms` | task 6 |
| 6 | `fix(evaluation): clamp HNSW k and test the indexes against real hnswlib` | task 7 |
| 7 | `fix(training): reject epochs below 1, bad labels and non-finite input` | task 8 |
| 8 | `fix(figures): validate renderer input and draw histogram bars at their bins` | task 9 |
| 9 | `fix(api): answer 422 for any non-finite number in a palette query` | task 10 |
| 10 | `test(cli): check what each CLI passes, not only that it calls` | task 11 |
| 11 | `test: replace the remaining weak and tautological checks` | task 12 |
| 12 | `test(arch): make the architecture and test-suite guards able to fail` | tasks 13-14 |
| 13 | `build(test): add an opt-in mutation-testing environment` | tasks 15-16 |
| 14 | `docs: state the test rules the gate enforces` | task 17 |

Each commit's tree is snapshotted with a temporary `GIT_INDEX_FILE` from `HEAD` plus named paths.
New files are `git add -N`'d first, or semgrep skips them. Each snapshot is gated in a clean
worktree and committed only on the owner's approval, as in specs 042-046.

## Task List

Line numbers are at 9d5f9c9. "Row n" numbers the 50 tests the rules trial found with three or
more checks, or with checks hidden in helpers. Each task names every row's file and line, so the
list needs no other source.

1. [ ] **Spec 046 record** (commit 1). The working-tree edit, as it stands.

2. [ ] **Hypothesis, profile, network guard** (commit 2)
   - `pyproject.toml`
     - Add `hypothesis>=6.177` to `testing`.
     - Make `norecursedirs = [".tox", ".vagrant", ".hypothesis", "build", "dist"]`.
   - Run `uv lock` with the gate's uv 0.14. Expect hypothesis 6.177.x plus the colorama marker
     simplification, and nothing else.
   - `.gitignore`: add `.hypothesis/`.
   - `tests/conftest.py`
     - Register and load `colors_of_meaning`: `derandomize=True`, `database=None`,
       `deadline=None`, `print_blob=True`, `max_examples=100`,
       `suppress_health_check=[HealthCheck.too_slow]`.
     - Add a session-scoped autouse fixture. It uses `pytest.MonkeyPatch.context()` to wrap
       `socket.socket.connect` and `connect_ex`.
       - A connection to an `AF_INET` or `AF_INET6` address that is not loopback closes the
         socket, then raises `RuntimeError("tests must not reach the network: <address>")`.
         `socket.create_connection` closes a socket only on `OSError`, so without the close a
         leaked socket's `ResourceWarning` would fail some later test under `-W error`. A
         `RuntimeError` is used rather than an `OSError` subclass, which urllib and sklearn
         would retry.
       - `AF_UNIX` and loopback addresses pass through.
       - Session scope means the guard is installed once, and Hypothesis's function-scoped
         fixture health check never sees it.
   - `test_suite_configuration.py`
     - The loaded profile's name.
     - Its settings tuple.
     - That a `@given` test runs under it.
     - A public-address connect raises the guard's error, written as
       `with socket.socket(AF_INET, SOCK_STREAM) as s: s.connect(...)`.
     - A connect to a listening `127.0.0.1:0` socket succeeds.
   - Patch `fetch_20newsgroups` at its use site in `test_train.py:279-282`,
     `test_interpretability.py:134-143` and `:159-164`.
   - Verify:
     - With `SCIKIT_LEARN_DATA` pointed at an empty directory, as on a fresh CI runner, the three
       tests fail at the parent under the guard and pass once patched.
     - Two consecutive local tox runs pass. The second run is the one that used to fail at
       collection, before `.hypothesis` was in `norecursedirs`.
   - `property_strategies.py`
     - 8-bit sRGB triples.
     - Lab colours within range.
     - Histograms: float64, non-negative, normalised, with `allow_subnormal=False`.
     - float32 embedding arrays (`width=32`).
     - Palettes of distinct in-gamut colours more than 2 ΔE apart.

3. [ ] **shared: colour conversion** (commit 3)
   - In `test_lab_utils.py`:
     - The nine-row reference table, the three inverses and the two ΔE values, each its own
       test, with `pytest.approx(abs=1e-3)`. Names say "D65 sRGB".
     - P1 over all 8-bit colours, with `@example`s for 0, 255 and the three primaries.
     - P2 with chroma `< 1e-4`.
     - P3 against `math.dist`, with the triangle inequality at `abs=1e-9`.
   - Rewrite rows 23-27, at :36, :45, :54, :63 and :72:
     - :36 becomes the grey-128 reference.
     - :45, :54 and :63 become exact RGB triples.
     - :72 becomes a round-trip maximum.
   - Delete `scale_to_lab_range` and its tests (:104-128).
   - Kills mutations 1-9.

4. [ ] **domain: `LabColor`, codebook, documents, dominance** (commit 3)
   - `LabColor`
     - The six-case boundary table and the two corners.
     - `from_unclamped` rejects NaN, inf and −inf in each component (fault fix).
     - P4 against `numpy.clip`, with `@example`s for NaN, ±inf and −0.0.
     - Rows 5 and 6 (`test_lab_color.py:6`, :32) become a tuple comparison.
     - Row 7 (:39) is deleted with `clamp`.
   - `ColorCodebook`
     - Grid colours 0, 1, 16, 256 and 4095.
     - The L1-versus-L2 palette.
     - `get_color(-1)` raises.
     - P5 against a brute-force nearest colour.
   - `ColoredDocument`
     - Value equality: equal, unequal by histogram, unequal by id, and unequal by sequence.
     - `==` against another type returns `False`.
     - Equal documents hash equal, and a document can go in a `set`.
     - Bin −1 raises.
     - P6.
     - Row 4 (`test_colored_document.py:28`) becomes one `assert_allclose`.
     - The tautological :55 asserts the exact histogram.
     - Delete the variance and autocorrelation tests at :38, :47, :83, :91, :99, :108 and :145.
       Keep :55 (rewritten above), :64, :68 and :74.
   - `RateDistortionPoint`: (6, 2) dominates (6, 4), and P13.
   - Kills mutations 10-16.

5. [ ] **application** (commit 4)
   - `QueryByPaletteUseCase`
     - The 8-colour-grid histogram [0.75, 0.25, 0, …].
     - Zero weights give a uniform histogram.
     - A non-finite weight raises.
     - `[1e308, 1e308]` gives the same matches as `[1, 1]`.
     - `[-1e308, -1e308]` gives the uniform histogram, as `[-1, -1]` does.
     - The razor-edge palette answers without error. Its weights are `0.7 * math.ulp(MAX)` twice
       and `MAX - math.ulp(MAX)`; it uses `math.ulp`, because `np.spacing` warns at collection
       under `-W error`.
     - P7.
     - Bare call :38.
     - Tautological :75 and :94: :94 asserts uniformity.
   - `CompressDocumentUseCase`
     - The mean ΔE of known off-grid colours.
     - 10 colours on a 1,000-colour grid cost 100 bits.
     - P8.
   - `RateDistortionSweepUseCase`: 25 bits over 2 sentences gives 12.5.
   - `CompareDocumentsUseCase`
     - A query with `document_id=None` is compared against id-less documents.
     - `test_compare_documents_use_case.py:67` (`test_should_skip_query_document_in_corpus`)
       pins the old exclusion by id. It is rewritten so that the query object itself is in the
       corpus (`[query_doc, doc2]` gives only `doc2`).
     - A different document that shares the query's id is kept.
     - `k=0` raises.
     - Rows 1 and 2 (:22, :51) become list equality.
   - `EncodeDocumentUseCase`
     - No sentences raises, naming the id.
     - Row 28 (:32) is split into 4 tests over a helper.
     - Row 45 (:48) inlines its helpers (:18, :25) into one list comparison.
   - `TrainColorMappingUseCase`
     - A NaN-scored first checkpoint is skipped.
     - All-NaN raises.
     - No checkpoint raises.
     - Row 3 (:107) becomes `(num_bins, seed) == (16, 7)` plus the embeddings check.
     - Bare call :100.
   - `EncodeTextToImageUseCase`: the audit event's fields are exactly the port-declared ones.
   - Bare calls in `test_encode_document_to_image_use_case.py:21` and
     `test_health_use_case.py:38` and :43.
   - Count-only tests:
     - `test_ablation_sweep_use_case.py:94` and `test_evaluation_suite_use_case.py:120` check
       `call_args_list`.
     - `test_evaluate_interpretability_use_case.py:262` keeps its count; the count is the caching
       behaviour.
   - Seeded RNG in `test_compression_comparison_use_case.py` (6) and
     `test_rate_distortion_sweep_use_case.py` (1).
   - Kills mutations 17-21.

6. [ ] **distances and compression** (commit 5)
   - Jensen-Shannon
     - √ln 2 on both paths with no smoothing.
     - 0.8325544945 with the default smoothing.
     - The per-pair NaN becomes 0.0, with the trial's shrunk pair pinned by `@example`.
     - `compute_distance` equals `scipy.spatial.distance.jensenshannon` of the smoothed,
       renormalised histograms bit for bit, on generated non-degenerate pairs.
     - P10.
   - Wasserstein
     - Regularisation 0 equals the exact √5.
     - P9 at `abs=1e-5` against ΔE.
     - Bare call :241.
     - :175 keeps its zero count, which is the laziness under test.
   - gzip
     - Rate equals `8 × len(gzip.compress(raw))`.
     - Empty input raises.
   - PQ
     - 160 bits for m = 20, d = 8.
     - 200 centroids cost 8 bits per code.
     - Error > 0 when only the last columns vary.
     - Fewer than 5 rows raise. This replaces `test_pq_compression_baseline.py:93`, which expects
       a 1-row input to compress. :85, which pins the in-sample fallback, is deleted with it.
     - Empty input raises.
     - P12: centroids ≥ 2, n ≥ 5, d divisible by m, duplication by `np.hstack([X, X])`.
   - Learned codebook
     - Asymmetric centres each have a palette colour within 1 ΔE (mutation 43).
     - Row 10 (:34) drops the length check.
     - Row 11 (:108) becomes exact sorted colours.
   - Seeded RNG in `test_gzip_compression_baseline.py` (4), `test_color_vq_compression_baseline.py`
     (3) and `test_pq_compression_baseline.py` (9).
   - Kills mutations 24-26 and 38-43. The PQ mutant whose fate depended on the unseeded draw
     becomes deterministic here, and task 16 kills or classifies it.

7. [ ] **evaluation** (commit 6)
   - New `TestRealHnswlib` in `test_pipeline_integration.py`, on real hnswlib with
     non-palindromic labels:
     - k = 5 with 3 training rows returns a prediction (fault fix).
     - k = 3 majority differs from 1-NN (mutation 30).
     - Reversed ids change the prediction (mutation 31).
     - The colour index maps rows to labels (mutation 32).
     - `rank(k=4)` with `num_candidates=2` over 6 training rows returns 4 entries (mutation 33).
   - HNSW unit tests
     - `k=0` raises.
     - `fit([])` raises.
     - `_majority_vote([])` raises, replacing :161.
     - Delete :177, which feeds a mocked −1.
     - Row 8 (:102): `predictions == [0, 1]`.
     - Row 30 (:35) is split into 5 tests over `_fit_with_mocked_index()`.
     - Row 39 (:77): `predictions == [0]`.
   - Colour classifier
     - `k=0` raises. This replaces :321, which builds a `k=0` classifier and expects class 0.
     - Empty vote raises, replacing :381.
     - :442, which expects class 0 with no training data, is replaced by `fit([])` raising.
     - Delete :421, which feeds a mocked −1.
     - A tie goes to the nearest neighbour (mutation 34).
     - Row 29 (:124) is split into 3 tests.
     - Row 38 (:145) splits out `test_should_set_ef_to_100_when_fitting`.
     - The count-only :220 checks the reranked pairs.
   - Colour retrieval core: `fit([])` raises.
   - Embedding retriever
     - Delete :112, which feeds a mocked −1.
     - `fit([])` raises.
   - TF-IDF
     - A separable corpus predicts [0, 1] (mutations 27, 28).
     - The baseline's `max_features=5000` and the vectoriser settings are pinned (mutation 29).
   - Metrics
     - Macro F1 is 3/7.
     - NDCG gives {2: 0.0, 3: 0.5}.
     - P11, including recall@k against an independent count.
     - Row 9 (:144): `set(recall_at_k) == {1, 2, 5}`.
   - Spearman evaluator
     - Constant input returns NaN under `-W error`.
     - A perfectly inverse subsample stays at −1 (mutation 37).
   - Validation selector
     - No checkpoint raises.
     - `TestRealCorpusDifferentialEquivalence` resolves `documents/` from
       `Path(__file__).resolve().parents[4]` instead of the working directory
       (`test_validation_accuracy_checkpoint_selector.py:30`).
   - PCA control: a row's colour does not depend on its batch-mates (mutation 44).
   - Kills mutations 27-37 and 44.

8. [ ] **training** (commit 7)
   - Mappers
     - `epochs=0` raises, for each of the three.
     - A NaN embedding raises.
     - Empty input raises.
     - A non-finite loss raises: the criterion is patched to return NaN.
     - Mismatched or out-of-range labels raise, replacing `test_should_validate_label_count_matches_embeddings` (`test_supervised_pytorch_color_mapper.py:110`).
     - Delete the two tests that patch `_run_training_loop` to return `None`
       (`test_structured_pytorch_color_mapper.py:150` and
       `test_supervised_pytorch_color_mapper.py:343`), with the guards they reached. A real
       one-epoch training restores the first epoch's state: its weights differ from the initial
       ones.
     - Fewer distinct normalised embeddings than clusters trains without the k-means
       `ConvergenceWarning`, which is an error under `-W error`. The input includes scaled
       copies of one row, which coincide after normalisation.
   - The structured loss is 136.12242 at `rel=1e-5` for a fixed prediction and target
     (mutation 23). The tolerance is not bit-exact, because float32 differs across CPUs.
   - New `TestRealTraining` in `test_pipeline_integration.py`
     - Each mapper trains two epochs on `default_rng(7)` vectors inside `torch.random.fork_rng()`.
       It records two checkpoints and every parameter is finite.
     - A real `TrainColorMappingUseCase` with the real Spearman evaluator skips a NaN checkpoint.
     - Saved weights reload into a fresh mapper that maps the same inputs to the same colours,
       at `abs=1e-6`. This replaces `test_pipeline_integration.py:256`.
   - Rewrite rows 12-19:
     - `test_pytorch_color_mapper.py:62` and :128.
     - `test_structured_lab_projector_network.py:31`, :42 and :84.
     - `test_structured_pytorch_color_mapper.py:58`, :121 and :269.
     - Rows 13 and 17 (`test_pytorch_color_mapper.py:128`, `test_structured_pytorch_color_mapper.py:58`)
       assert a value, not only `isinstance`: `embed_to_lab(x).to_tuple()` equals the network's
       own output for `x`, clipped to the Lab ranges and computed inline in the test, at
       `abs=1e-5`.
   - Tautological `test_supervised_pytorch_color_mapper.py:54`, :62 and :70 assert values.
   - Bare calls `test_tsv_concreteness_lexicon.py:21` and `test_authorship_scaling_sweep.py:169`
     and :178.
   - Seeded RNG in the three mapper test files: every draw that remains after the deletions
     (6, 18 and 26 at HEAD).

9. [ ] **visualisation** (commit 8)
   - Real Agg tests in `test_matplotlib_figure_renderer.py`'s new `TestRealAggRendering`, writing
     to `tmp_path` and reading the image back with `matplotlib.image.imread`:
     - A class absent from the predictions gives a 3×3 matrix.
     - A true or predicted label outside the names raises in the confusion matrix.
     - Empty input raises.
     - One document raises.
     - A label outside the names raises in t-SNE.
     - Identical histograms raise, and so do histograms 1e-30 apart. These also run in a
       subprocess with `ulimit -c 0` and without `-W error`: the parent exits 139 with a
       segmentation fault, and the fix raises the `ValueError`.
     - Histograms 1e-6 apart still render.
     - 12 classes write a non-empty PNG.
     - Histogram bars sit at bins {6, 7}.
     - Histograms whose labels match no entry of `label_names` raise `ValueError`, where the
       parent raises `ZeroDivisionError`.
     - The 10-colour palette's padding cells read back as the figure's white background, not
       black.
     - Signatures reject empty names and a wrong-length histogram.
   - Existing mocked tests the fixes would break:
     - The four t-SNE tests (:282, :317, :352, :387) use two identical histograms. They get two
       distinct histograms.
     - :424 expects `confusion_matrix` called without `labels`. It expects
       `labels=range(2)`.
   - Bare calls :48, :159, :183, :449 and :537 check arguments.
   - Count-only tests:
     - :317, :474, :554, :638 and :816 check arguments.
     - :677 keeps its zero count.
   - Pillow
     - The data palette has 256 distinct entries (mutation 45).
     - P14 over Unicode text with `\r\n`.
     - P15 over the strategies' palettes.
     - A deterministic book-length text (about 600 kB, mixed scripts, `\r\n`) round-trips byte
       for byte.
   - If P15 fails, the README and docs sentence is reworded in commit 14, and P15 is narrowed to
     what holds.

10. [ ] **API** (commit 9)
    - The DTO's `allow_inf_nan=False` and the validation handler from the API trial. There is no
      sum validator on `colors` (Decision 7). The use-case changes landed in commit 4.
    - `TestNonFiniteRequestConformance` in `test_main_app.py`
      - Raw `content=` bodies with a JSON content type.
      - Each of {l, a, b, weight, k} × {NaN, Infinity, −Infinity, 1e400, −1e400, "NaN", "inf",
        "Infinity"}, with and without a corpus, at positions 0 and 1 of the palette.
      - Each body gets 422.
      - Each body parses with a `parse_constant` that raises, and validates against the snapshot's
        `HTTPValidationError`.
    - `[1e308, 1e308]` gets 200 with the same matches as `[1, 1]`, and the razor-edge palette
      gets 200. Both are regression rows here: they pass at the parent because commit 4 fixed
      the use case. They are shown failing with commit 4's rescale reverted.
    - Run the table at the parent. Every bare-token row fails there with 500, except that
      `weight` = `Infinity` or `1e400` gets 503 without a corpus.
      - Quoted strings in `l`, `a`, `b` and `k`, and a quoted `"NaN"` weight, already get 422,
        because the coerced value fails a bound or integer parsing. They are regression rows.
      - Quoted `"inf"` and `"Infinity"` weights fail at the parent: 500 with a corpus, 503
        without.
    - New `TestRealPaletteQuery` in `test_pipeline_integration.py`
      - A real use case and EMD calculator over a 64-colour grid corpus.
      - Exact matches and distances.
      - `k` above the corpus size.
    - Controller test `test_query_controller.py:136` asserts
      `palette=[(LabColor(10, -100, 100), 3.0)], corpus_docs=ANY, k=3` (mutation 22).
    - Rename `test_main_app.py:161` and :178.
    - Row 40 (`test_main_config.py:20`) is deleted; :12 and :46 cover it.
    - Delete `get_global_container` and `_global_container`, the whole `TestContainerConstruction`
      class (`test_main_app.py:341-357`, whose first test reads `_global_container`), the
      `get_global_container` import at :24, and the `importlib` and `Container` imports if
      nothing else uses them.
    - `OPENAPI_CONTRACT` is unchanged, and the snapshot test passes without an edit.

11. [ ] **CLI tests** (commit 10)
    - Bare calls with argument checks:
      - `test_decode_image.py:62`
      - `test_encode.py:47`, :97 and :112
      - `test_encode_image.py:75`
      - `test_encode_lossless.py:45`
      - `test_eval.py:80`, :177, :187 and :555
      - `test_train.py:356`
      - `test_visualize.py:40`, :82, :148, :182 and :216
      - `test_visualize_corpus.py:173` and :194
      - `test_visualize_documents.py:177` and :274
    - Count-only tests:
      - `test_compare_objectives.py:160`, :183, :460, :506 and :513 check arguments.
      - :176, :201 and :558 keep their counts, which are the behaviour.
      - `test_compress.py:129` asserts the printed text.
      - `test_interpretability.py:138` asserts the split names.
      - `test_rate_distortion.py:500` asserts the (distance, seed) pairs.
    - Rows 22, 31, 32 and 41-44:
      - `test_eval.py:198` joins the printed text.
      - `test_encode.py:65` is split into 3.
      - `test_eval.py:160` is parametrised.
      - `test_encode.py:112` is split into 2.
      - `test_eval.py:254` is split into 3-4 over an `ExitStack` helper, keeping the
        classification-path "Bits per token" check.
      - `test_eval.py:357` is split, keeping execute-once.
      - `test_train.py:447` is split, keeping `encode_batch`-once.
    - Seeded RNG in `test_compress.py` (4).

12. [ ] **remaining weak checks** (commit 11)
    - `test_use_case_orchestration.py`
      - Bare calls :310, :319, :328, :358 and :390.
      - Tautological :61.
      - Renames at :71, :81, :178 and :189.
      - Seeded RNG (3).
    - `test_pipeline_integration.py:81` asserts a value.
    - Rows 20 and 21: `assert loaded == codebook` in the two repository tests.
    - Rows 33-35 and 47-50 in `test_synesthetic_config.py`
      - :84 and :101 become equality with a whole config.
      - :638, :75, :276, :291 and :311 are parametrised.
      - Their helpers are inlined.
    - Rows 36, 37 and 46 in `test_sentence_embedding_adapter.py`: two split-outs and one list
      equality.
    - `test_dataset_repository.py:37-69`: the port is abstract (`TypeError` on instantiation),
      and it names its three methods (`get_samples`, `get_label_names`, `get_num_classes`).
    - Delete the empty nested DTO test package.

13. [ ] **architecture guards** (commit 12), in `test_architecture.py` and
    `test_synesthetic_architecture.py`
    - The graphlib cycle test over `collect_imports("colors_of_meaning", walk)`.
    - The infrastructure → interface rule, with the dataset rule's interface half removed.
    - The domain and application allowlists, which use `recurse_imports` through
      `_only_standard_library_numpy_and(*prefixes)`. These remove the grounding-report,
      narrative-arc, interpretability-numerics and Anthropic rules.
    - The Argon2 rule reads `recurse_imports`.
    - The CLI rule moves into `test_architecture.py`. It matches the dotted names returned by a
      new helper, `_cli_module_names()`, which lists `colors_of_meaning.interface.cli.<stem>` for
      every CLI file whose main guard calls `run_cli`. `_cli_main_guards()` returns AST nodes, so
      `.match()` cannot take its output. The helper is checked to return 23 names.
    - Remove `test_should_allow_all_layers_to_import_shared` and the five duplicates. Keep each
      in `test_architecture.py`.
    - Injections, each run once and reverted:
      - a 2-module cycle and a 3-module cycle (top-level and in a function body);
      - `import colors_of_meaning.interface.cli.entry_point` in an `ml/` module;
      - `import fastapi` and `import matplotlib` in `domain/model/lab_color.py`, the latter
        through a helper module;
      - `import torch` in a use case;
      - `import argon2` behind a helper.
    - Each injection fails its guard, and HEAD passes.

14. [ ] **test-suite gates** (commit 12), appended to `test_architecture.py`, reusing `_parsed`,
    `_called_name` and `_is_call_to`
    - The naming gate and its companion.
    - The placement and ceiling gates, as prototyped in the rules trial.
    - A bare-call gate.
      - It flags a test whose checks are all argument-less `assert_called_once()` or
        `assert_called()` calls, or asserts on `.called`.
    - A seeded-randomness gate.
      - It does not use `_called_name`, which returns only the last attribute and would flag a
        seeded generator's `rng.normal(...)`.
      - It flags an `ast.Attribute` whose value is `Attribute(Name in {np, numpy}, "random")`
        and whose name is a module-level function: `rand`, `randn`, `randint`, `random`,
        `random_sample`, `choice`, `normal`, `uniform`, `shuffle`, `permutation` or `seed`. It
        also flags `from numpy.random import <one of those>`.
      - `default_rng` and `Generator` are allowed.
      - `test_determinism.py` is allowed by name, because its subject is the global RNG.
      - A companion check: `np.random.default_rng(0).normal(...)`, `rng.uniform(...)` and
        `random.Random(0).shuffle(...)` in a planted module are not flagged.
    - Plant one violation per gate in a scratch copy, then check the flagged list equals the
      plant. Scan an empty directory and check the companion fails.
    - Time the five scans together: they must take under two seconds.

15. [ ] **mutation environment** (commit 13)
    - Add `[dependency-groups] mutation`, `[tool.mutmut]` and `[testenv:mutation]` from the
      mutmut trial.
      - The 14 `only_mutate` paths.
      - `mutants_dir = "build/mutants"`.
      - `process_isolation = "forkserver"`.
      - The three `do_not_mutate_patterns`.
      - `disable_mutation_types` for the string case changes.
      - The `also_copy` list.
      - `pytest_add_cli_args` with `-p no:random_order`, the gate's `-W` flags, and
        `--ignore` for `tests/colors_of_meaning/test_architecture.py` and
        `tests/colors_of_meaning/test_synesthetic_architecture.py`. Every mutated module imports
        `mutmut.mutation.trampoline`, which the domain and application allowlists reject. A
        source-structure test cannot kill a mutant anyway.
      - `--max-children {env:MUTMUT_MAX_CHILDREN:3}`.
    - Add `build/*` to xenon's exclude.
    - Run `uv lock` with uv 0.14.
    - Docs
      - `docs/cli.md` gains a `mutation` section. It notes `OMP_NUM_THREADS=1` for many
        children, and `ulimit -c 0` because a segfaulting mutant can write a core dump of over a
        gigabyte.
      - The README Development table gains the row.
    - Checks
      - On top of commit 12, `tox -e mutation` completes its stats run, its clean run and the
        mutant runs. Run it once with a planted failing test to see the clean run stop it.
      - After a run, plain `tox` passes.
      - `git status --porcelain` is unchanged.
      - `tox -l` lists only `default`.

16. [ ] **kill the survivors** (commit 13)
    - Run `tox -e mutation` with the environment from task 15 over commit 12's tests.
    - For each survivor, write a killing test in the module's existing test file, or classify it
      in the SPEC: equivalent, numerically negligible (with the measured effect), or logging.
    - Re-run until no real gap is left.
    - Record per module, before and after: mutants, killed, survived and score.

17. [ ] **docs and approvals** (commit 14)
    - `.claude/CLAUDE.md` (approved)
      - :294-305 takes the naming rule text from the SPEC.
      - :40-45 gains the gate sentence.
      - :505-506 says the `mutation` environment adds its group with `dependency_groups`.
      - :572-573 and :588 give the focused command.
      - :613 and :626 restate the rule.
    - The skills (approved)
      - `test-generator/SKILL.md`: the naming rule at :13, :49-67 and :492; the focused command
        at :480-481; "exactly ONE assertion" at :28 and :491; "ALWAYS use `assert_that`" at :503.
      - `plan/SKILL.md:88`.
      - `.claude/skills/README.md`: :32, :161 and :231.
      - `hexagonal-architecture-scaffolder/references/existing-feature-example.md:151`.
      - `test-driven-development/SKILL.md`: the `npm test path/to/test.test.ts` examples at :118
        and :173 become `tox -- tests/path/test_x.py --cov-fail-under=0`.
    - Repository docs
      - README.MD:559 and `.specs/ROADMAP.md:81` state the new naming rule.
      - The ROADMAP gains the spec 047 entry.
      - README.MD:253-255 and `docs/cli.md:429-432` match P15's result.
    - The SPEC's Verification section.
    - Then run the docs guard tests.

## Acceptance Criteria Coverage

| SPEC section | Tasks |
|---|---|
| Reference values | 3, 4, 6 |
| Every surviving mutation is killed | 3-11 (by row: 1-9 task 3; 10-16 task 4; 17-21 task 5; 22 task 10; 23 task 8; 24-26 and 38-43 task 6; 27-37 and 44 task 7; 45 task 9) |
| Property tests | 2 (setup), 3-7, 9 |
| Un-mocked integration tests | 7, 8, 9, 10 |
| Fault fixes | 4, 5, 6, 7, 8, 9, 10 |
| Weak checks | 4-12, 16 |
| Gate tests for the test suite | 14 |
| Test rules in CLAUDE.md and the skills | 17 |
| Architecture guards | 13 |
| Test environment | 2, 7, 9, 12 |
| Mutation testing | 15, 16 |
| Dead code | 3, 4, 10 |
| README and docs | 15, 17 |
| Gate | every commit |

## Testing Strategy

- **TDD per fault.** Write a failing test at the parent, then make it pass. For a mutation, apply
  it, see the new oracle fail, then revert.
- **Hand-run mutations.** The 45 mutations are re-applied with the investigation's harness
  against each commit that should kill them. The result is recorded in the SPEC.
- **Property tests.**
  - Settings come from the profile only.
  - Edge cases are pinned with `@example`.
  - Run each module's properties under the tox venv: the gate's data is what counts.
  - Coverage is also checked with `-m "not hypothesis"`.
- **Real-library tests.**
  - Real hnswlib with `set_num_threads(1)` and `random_seed=100`.
  - torch inside `fork_rng()`, so the global RNG does not leak into other tests under
    `--random-order`.
  - matplotlib's Agg backend, with figures closed in `finally`.
  - No sentence-transformers model and no dataset download.
- **Focused iteration.** Use `tox -- <path> --cov-fail-under=0`, or the fast venv
  (`PYTHONPATH=src`). Plain `tox` gates every commit.

## Observability Plan

There are no new log events. `EncodeTextToImageUseCase`'s audit event drops `cell_size`, and its
test asserts the exact field set. Every new `ValueError` message names the bad value or the
document id, so a CLI failure explains itself.

## Risks and Mitigations

- **Hypothesis data differs by environment.** It derandomises from the code under test, and
  `PYTHONPATH=src` and the installed package differ. The mitigations are Decision 15's coverage
  check, `print_blob` and `@example` pins.
- **torch's global RNG leaks** from a real-training test and drops a stochastic coverage line
  elsewhere under `--random-order`. Every real-training test runs inside
  `torch.random.fork_rng()`, and the mapper constructors' seeding is left as is.
- **float32 drift across CPUs** (about 1e-7). Torch results are compared with a relative
  tolerance, or against an inline reference computation, never bit for bit.
- **Converting a test to a seeded generator changes its data.** A test that only passed for
  the old draw is fixed by choosing a meaningful input, never by loosening a tolerance.
- **The ceiling rewrite of the 27 same-result tests could weaken a check.** Each rewrite keeps
  or tightens what was checked. Where a check is dropped as implied, the implication is shown by
  the mutation that it would have caught.
- **A stale `build/lib` resurrects deleted modules** in coverage and xenon. `build/*` is
  excluded from xenon, and `rm -rf build /tmp/.tox` runs before each local gate.
- **semgrep skips untracked files.** New files are `git add -N`'d before a snapshot is gated.
- **`-W error`**
  - numpy's overflow warning: the rescale runs under `np.errstate(over="ignore")`.
  - `np.spacing(MAX)` warns at collection: use `math.ulp`.
  - The k-means convergence warning: the cluster count is clamped.
  - Uncompiled bytecode in mutmut's copy: `--compile-bytecode` is already in the runner flags.
- **xenon grade A.** Validation lives in small helpers, and the non-finite sanitiser is the JSON
  round trip.
- **mutmut**
  - Forked children deadlock on torch, so use forkserver.
  - A segfaulting mutant can write a core dump, hence the `ulimit -c 0` note.
  - It exits 0 with survivors, so the score is read from `mutmut export-cicd-stats`.
- **Committed outputs.**
  - Commit 5 changes the per-pair Jensen-Shannon distance, which reranks the colour
    classifier's shortlist in committed stages. Commit 6 changes the Spearman evaluator, and
    commit 7 training validation. The bit-equality test against scipy is the main protection
    for commit 5.
  - After commit 13, run `./bin/generate` once. Expect `reports/` unchanged apart from the known
    PNG version stamp and the timing column.
- **Gate time.** The suite's wall time is measured against `main` at commits 2, 8 and 13. Any
  property test over 1 s gets smaller strategies, not fewer properties.
