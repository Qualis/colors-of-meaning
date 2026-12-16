# Plan: Control rows and chance floors for the result tables

## Implementation Strategy

The work splits into a core (a new value object, a use case, a port default and adapters) and
two report generators that consume it. No report output changes until the generators switch
over, so the gate stays green on every commit. The core does change one shared path:
`EvaluateUseCase` gains a call to the classifier on every evaluation. So every existing test that
drives it with a bare `Mock()` classifier must give the new method a return value in the same
commit.

1. **Domain and application.**
   - `ChanceFloor`, a pure value object with an exact rational closed form.
   - A default `Classifier.representation_bits_per_document()` returning `None`.
   - A new `EvaluationResult` field, which `EvaluateUseCase` fills from the fitted classifier.
   - `ChanceFloorUseCase`, which loads the same samples `EvaluateUseCase` does.
2. **Infrastructure.**
   - One shared core, `DocumentColorRetrievalCore`, plus a classifier and a retriever over it,
     following the spec-025 shared-core pattern (`color_histogram_retrieval_core.py`).
   - The core embeds whole texts with `encode_batch` and maps them through the `ColorMapper` port
     to one Lab colour each, stored as float32. With a `ColorCodebook` it stores each colour's code
     index instead, and measures distance between the codebook's float64 palette colours.
   - It searches every reference by Euclidean distance in chunks.
   - The classifier applies an order-free, tie-inclusive vote.
   - `ColorHistogramClassifier` and `HNSWClassifier` report their representation bits.
3. **`eval_suite`.**
   - The two control methods.
   - Distance-column labels.
   - `bits/doc` read from results, replacing the hard-coded map and `EvaluationCell.bits_per_token`.
   - One chance row per dataset, from `ChanceFloorUseCase`.
   - The rewritten header.
4. **`authorship`.**
   - The two controls and `hnsw`.
   - `--distance` honoured for the held-out colour row through `eval._create_distance_calculator`.
   - `bits/doc`, through the `AuthorshipHeldOut` field rename; the use case reads bits from
     results.
   - Corrected prose.
5. **Regenerate at the committed budgets.** `reports/eval_results.md` and
   `reports/documents_authorship.md`, through `./bin/generate --only eval-suite` and `--only
   authorship`, after the `eval-suite` stage gains the new `--methods`. Then check that no
   committed number moved.
6. **Raise the budgets (Decision 11).** The IMDB and 20 Newsgroups `eval_suite` budgets go to
   4,000 in a separate commit, which regenerates `eval_results.md` again.
7. **Docs.**
   - README, `docs/design.md` and `docs/cli.md`, written from the final reports.
   - Guard tests.
   - The ROADMAP entry.

Files to create (each is required: there is no existing home for it):
- `src/colors_of_meaning/domain/model/chance_floor.py`
- `src/colors_of_meaning/application/use_case/chance_floor_use_case.py`
- `src/colors_of_meaning/infrastructure/evaluation/document_color_retrieval_core.py`
- `src/colors_of_meaning/infrastructure/evaluation/document_color_classifier.py`
- `src/colors_of_meaning/infrastructure/evaluation/document_color_retriever.py`
- `tests/colors_of_meaning/domain/model/test_chance_floor.py`
- `tests/colors_of_meaning/domain/service/test_classifier.py` (the port default; there is none
  today)
- `tests/colors_of_meaning/application/use_case/test_chance_floor_use_case.py`
- the three adapters' test modules under `tests/colors_of_meaning/infrastructure/evaluation/`

The three adapters mirror the existing `color_histogram_*` triple file for file. Everything else is
an edit.

Two rejected shapes:
- **Routing the controls through `ColorHistogramRetrievalCore`.** Its cosine shortlist is
  degenerate on one-hot histograms (66–95% of the 100 slots hold a different code, in arbitrary
  order; SPEC Evidence). It also cannot hold a continuous Lab colour.
- **A chance "classifier"** (`DummyClassifier`). It gives a single draw, not the expectation, and
  has no ranking.

## Layer Changes

### Domain Layer (`src/colors_of_meaning/domain/`)

- `model/chance_floor.py` (new):

  ```python
  @dataclass(frozen=True)
  class ChanceFloor:
      accuracy: float
      majority_class_accuracy: float
      mrr: float
      recall_at_k: Dict[int, float]

      @classmethod
      def from_labels(cls, reference_labels, query_labels, k_values) -> "ChanceFloor": ...
  ```

  - **Validation.** References, queries and `k_values` must be non-empty, and every k positive;
    otherwise `ValueError`.
  - **Recall and MRR.** Per distinct query label, compute n = the count of that label among the
    references and N = `len(reference_labels)`. Then, in `fractions.Fraction`:
    - hit@k = 1 − C(N − n, k′)/C(N, k′), with k′ = min(k, N);
    - MRR@D = Σ_{r=1..D′} (1/r) · Π_{i=0..r−2} (N − n − i)/(N − i) · n/(N − r + 1), with
      D = max(`k_values`) and D′ = min(D, N).
  - **Weighting.** Weight each label by its query count, then convert to `float` once.
  - **Accuracy.** The share of queries whose label occurs among the references, divided by C, the
    number of distinct reference labels.
  - **Majority-class accuracy.** The share of queries whose label is the most frequent reference
    label, with ties going to the lowest label.
  - **Imports and complexity.** It imports `dataclasses`, `fractions`, `math`, `collections` and
    `typing` only. Split it into small module-level helpers (`_hit_probability`,
    `_reciprocal_rank_expectation`, `_majority_label`) to keep xenon at grade A.
- `service/classifier.py`: add a non-abstract
  `def representation_bits_per_document(self) -> Optional[float]: return None`.
- `model/evaluation_result.py`: add `representation_bits_per_document: Optional[float] = None`,
  validated non-negative beside `_validate_bits_per_token` (`evaluation_result.py:30-32`).
- `model/authorship_report.py`: rename `AuthorshipHeldOut.bits_per_token` to
  `representation_bits_per_document`. It has no users outside the authorship report path
  (`grep` before editing).
- No imports from application, infrastructure or interface.

### Application Layer (`src/colors_of_meaning/application/`)

- `use_case/evaluate_use_case.py`: after `predict`, return
  `dataclasses.replace(result, representation_bits_per_document=self.classifier.representation_bits_per_document())`.
  - The `bits_per_token` parameter stays for `eval`, `ablate`, `rate_distortion` and
    `compare_objectives`.
  - No type guard is added for mocks; the tests set a return value instead (Task 3).
- `use_case/chance_floor_use_case.py` (new): `ChanceFloorUseCase(dataset_repository)` with
  `execute(k_values, max_samples, seed) -> ChanceFloor`.
  - It loads the train and test samples exactly as `EvaluateUseCase.execute` does, and calls
    `ChanceFloor.from_labels`.
  - It logs `Computed chance floor` with `correlation_id`, the repository class name, both counts
    and the floor's values.
- `use_case/evaluation_suite_use_case.py`:
  - delete `EvaluationCell.bits_per_token`;
  - call `evaluate_use_case.execute(max_samples=..., seed=...)` and
    `retrieval_use_case.execute(max_samples=..., seed=...)`;
  - the log payload's `bits_per_token` becomes `representation_bits_per_document`, read from
    `evaluated.result`.
- `use_case/authorship_report_use_case.py`: remove the `bits_per_token` parameter from
  `execute` and `_evaluate`. `AuthorshipHeldOut.representation_bits_per_document` takes
  `result.representation_bits_per_document`. The scaling sweep's own `execute(bits_per_token=None,
  …)` call (`authorship_scaling_sweep.py:255`) is a different method and is not touched.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

- `evaluation/document_color_retrieval_core.py` (new): `DocumentColorRetrievalCore`.

  ```python
  DISTANCE_TIE_TOLERANCE = 1e-9

  def __init__(self, embedding_adapter: SentenceEmbeddingAdapter, color_mapper: ColorMapper,
               codebook: Optional[ColorCodebook] = None, query_chunk_size: int = 512) -> None
  def fit(self, samples: List[EvaluationSample]) -> None
  def coordinates_of(self, texts: List[str]) -> npt.NDArray[np.float64]
  def distances_to_references(self, query_coordinates) -> Iterator[npt.NDArray[np.float64]]
  def representation_bits_per_document(self) -> float
  ```

  - **Embedding.** `coordinates_of` embeds the texts with `encode_batch(texts, batch_size=32,
    show_progress=False)` and calls `color_mapper.embed_batch_to_lab`.
  - **Lab path.** It returns (l, a, b) rows rounded through float32, which is what is stored, as
    float64 for the distance.
  - **Code path.** With a codebook, it stores `codebook.quantize_batch(colors)` as the code
    indices. It returns the matching rows of a float64 palette array built once from
    `codebook.colors`. Distances then match `WassersteinDistanceCalculator`'s float64 ground cost.
  - **Search.** `distances_to_references` yields one (chunk, N) Euclidean matrix per chunk of
    queries.
  - **Bits.** `representation_bits_per_document` returns 96.0 for Lab and
    `math.log2(codebook.num_bins)` for code. It raises `RuntimeError` if the core is not fitted.
- `evaluation/document_color_classifier.py` (new): `DocumentColorClassifier(Classifier)`, built
  as `(core, k=5)`.
  - `fit` delegates to the core.
  - `predict` embeds every query once and walks the distance chunks.
  - **Voters.** For each query, `kth = np.partition(row, min(k, N) − 1)[min(k, N) − 1]`, and the
    voters are `np.flatnonzero(row <= kth + DISTANCE_TIE_TOLERANCE)`.
  - **Winner.** The label with the most voters wins, then the smallest `math.fsum` of its voter
    distances, then the lowest label. This lives in `_winning_label`, a pure helper.
    `math.fsum` is correctly rounded, so the sum does not depend on reference order; `np.sum`
    does.
  - It raises `RuntimeError` before `fit`, as `ColorHistogramClassifier` does.
  - It delegates `representation_bits_per_document` to the core.
- `evaluation/document_color_retriever.py` (new): `DocumentColorRetriever(Retriever)`, built as
  `(core)`.
  - `search(query, k)` embeds one query and stable-argsorts its distance row.
  - It returns `[(training_sample, distance)]` for the first min(k, N).
- `evaluation/color_histogram_retrieval_core.py`: add `representation_bits_per_document()`,
  `math.log2(histogram_dim)` times the mean of `len(doc.color_sequence or [])` over
  `training_docs`. One `is None` check on `index` and `histogram_dim` raises `RuntimeError` when
  the core is not fitted, so an unfitted call never reaches `log2(None)`.
- `ColorHistogramClassifier.representation_bits_per_document()` delegates to the core, so the
  fitted check lives in one place.
- `evaluation/hnsw_classifier.py`: `representation_bits_per_document()` raises `RuntimeError`
  when `self.dimension is None`. Otherwise it returns `float(self.dimension * 32)`, matching the
  float32 vectors it indexes.
- `TFIDFClassifier` and every other classifier inherit `None`.

### Interface Layer (`src/colors_of_meaning/interface/`)

- `cli/eval_suite.py`:
  - **Methods.**
    - `DEFAULT_METHODS = ["color", "document_color", "document_code", "tfidf", "hnsw"]`.
    - `_RETRIEVAL_CAPABLE = {"color", "document_color", "hnsw"}`.
    - Delete `_BITS_PER_TOKEN`.
    - `_build_classifier` gains one branch for both controls:
      `if method in _DOCUMENT_COLOR_METHODS: return _build_document_color_classifier(...)`.
      The helper chooses the codebook or `None` from the method name, so the dispatcher stays at
      A(5) and holds no ternary. `_build_retriever` gains a `document_color` branch the same way.
  - **Cells.** `_build_cell` drops `bits_per_token`.
  - **Columns.**
    - `_reported_distance`: `color` keeps the cell's distance; `document_color` and
      `document_code` read `euclidean`; `hnsw` reads `cosine`; anything else reads `n/a`.
    - `_result_columns` renames `bits/token` to `bits/doc`.
    - `_result_row` reads `evaluated.result.representation_bits_per_document`: `.1f` for
      fractional values, `.0f` when whole, `n/a` when `None`.
  - **Chance rows.**
    - New `_chance_floors(args, seed) -> Dict[str, ChanceFloor]` runs
      `ChanceFloorUseCase(_setup_dataset(name)).execute(args.k_values, budget, seed)` per
      dataset.
    - `_result_rows(evaluated_cells, chance_floors)` emits each dataset's method rows, then its
      chance row.
    - `_chance_row(dataset, budget, floor, retrieval_reported)` writes `chance` with `n/a`
      distance, macro-F1, bits and seconds, the accuracy, and the MRR and recall@k floors when
      retrieval is reported.
    - `_print_table` and `_write_report` take the floors as a required argument, and the five
      existing test call sites are updated (Task 11).
  - **Header** (`_report_lines`), worded in American English like the other reports. The
    existing title and the "Every row is produced by the command below" sentence stay. The
    opening sentence names the controls and chance beside TF-IDF and HNSW. Every new line sits
    above the provenance line, so `## Results` still directly follows it
    (`test_eval_suite.py:291-294`).
    - **Ranking.** `_EXACT_RANKING_STATEMENT` becomes "Color rows shortlist the 100 nearest
      training documents by cosine similarity over the 4,096 histogram bins (approximate HNSW),
      then re-rank them by exact Earth-Mover distance over the colors each document uses; ties
      keep their cosine order." For other distances the sentence is "Color rows shortlist … then
      re-rank them by {distance} distance; ties keep their cosine order." Only this sentence
      starts with "Color rows shortlist", which the test helper keys on (Task 11).
    - **Votes.** Color rows take a majority of the five nearest after re-ranking, and `hnsw` a
      majority of the five nearest by approximate cosine. In both, a label tie goes to the label
      met first.
    - **Controls.**
      - `document_color` and `document_code` embed the whole text and map it to one color (three
        float32) or its 12-bit palette code. They rank every training document by Euclidean Lab
        distance, which between one-color documents is the Earth-Mover distance.
      - They vote with every training document at or within the fifth-nearest distance. A label
        tie goes to the smaller summed distance, then the lower label.
      - Because documents sharing a code tie, `document_code` often votes with more than five,
        and it is classification-only.
      - `hnsw` is the full 384-dim whole-text embedding, ranked by approximate cosine similarity.
      - TF-IDF is logistic regression over a 5,000-term vocabulary.
      - Whole-text rows see at most 256 word-pieces per document; color rows see every sentence.
      - The projector was trained with labels on whole-text embeddings, so the whole-text controls
        use it as trained and only the color histogram feeds it sentences. That may favor the
        controls, as truncation may favor the histogram.
    - **Chance.** "chance is the exact expectation of uniformly random labels and of a uniformly
      random ranking of the training documents, scored as every row is. Recall@k means a
      same-class document in the top k; MRR is truncated at depth {max k}. Macro-F1 is not
      computed for chance."
    - **Bits.** `bits/doc` is the size of the representation each method compares, per training
      document: 12 bits per sentence code for color. The color evaluation index itself holds a
      dense 4,096-bin histogram per document.
  - **Results note.**
    - `_results_note` names the retrieval-capable methods (`color`, `document_color`, `hnsw`) and
      the classification-only ones (`document_code`, `tfidf`).
    - It says why `document_code` is classification-only: any single ranking within a code is
      arbitrary, and the expectation over tie orders is a follow-up.
    - It gives one majority-class accuracy per dataset.
  - **Composition.** `main` builds the floors after `suite.execute` and passes them to
    `_print_table` and `_write_report`.
- `cli/authorship.py`:
  - **Distance.** `distance: DistanceChoice = "jensen_shannon"` (imported from `eval`).
    `_build_color_classifier` takes `_create_distance_calculator(args.distance, codebook,
    config)`. Its `jensen_shannon` branch builds the same
    `JensenShannonDistanceCalculator(smoothing_epsilon=config.distance.smoothing_epsilon)`, so
    0.1083 cannot move. `_build_scaling_sweep` is untouched and stays on Jensen-Shannon.
  - **Methods.**
    - `methods` defaults to `["color", "document_color", "document_code", "tfidf", "hnsw"]`.
    - `_build_classifier` gains one branch for both controls (`DocumentColorClassifier` over a
      `DocumentColorRetrievalCore`, its codebook chosen inside the helper) and one for `hnsw`
      (`HNSWClassifier(embedding_adapter, k=args.k_neighbors)`).
    - If the dispatcher passes A(5), it becomes a method-to-builder mapping.
  - **Bits.**
    - Delete `COLOR_BITS_PER_TOKEN` and `_bits_per_token`; `main` stops passing bits.
    - `_held_out_rows` reads `row.representation_bits_per_document`, and its header becomes
      `| method | bits/doc | test accuracy | macro-F1 |`.
    - `_format_bits` keeps "—" for `None`, uses `.0f` when whole and `.1f` otherwise.
  - **Prose** (`_report_lines`).
    - The title "training, evaluating and testing" becomes "evaluating and testing".
    - "This report trains" becomes "This report evaluates the trained".
    - "(12 bits/token)" becomes "(12 bits per sentence code)".
    - **The held-out paragraph:**
      - defines the controls, the votes and `hnsw` as in `eval_suite`, the document being a
        paragraph;
      - names the shortlist and the distance from `args.distance`;
      - says the scaling sweep and its manifest use Jensen-Shannon whatever `--distance` says;
      - says TF-IDF is a 5,000-term vocabulary feeding logistic regression;
      - notes the 256-word-piece cut;
      - notes that the test set is 22 works, one per author, so a gap of a few points between rows
        is within noise.
    - **The projector paragraph** states that:
      - the projector was trained on whole-paragraph embeddings;
      - its checkpoint was selected on one-code-per-paragraph validation accuracy, and that
        selection is noisy;
      - every reference paragraph was in its training set.

      So the split between the full-embedding and color rows describes this checkpoint, not a
      measured cost of 12-bit color.
    - **The t-SNE caption** (`:239-240`) describes the projection without claiming author clusters.
    - `bits/doc` is defined as in `eval_suite`.

### Shared Layer (`src/colors_of_meaning/shared/`)

No change.

### Outside `src/`

- `bin/generate`: the `eval-suite` stage's `--methods` becomes
  `color document_color document_code tfidf hnsw`, and under Decision 11 its `--budgets` becomes
  `4000 4000 4000`. The `authorship` stage passes no `--methods`, so it picks up the defaults. Any
  stage-time hints are re-measured.
- `reports/eval_results.md` and `reports/documents_authorship.md`: regenerated, never
  hand-edited.
- README.MD, `docs/design.md`, `docs/cli.md`, `.specs/ROADMAP.md`.

## Dependency Injection

There are no Lagom registrations. The API container is untouched, and the CLIs keep composing
adapters in their factory closures:
- `DocumentColorRetrievalCore` receives the shared `SentenceEmbeddingAdapter`, the loaded
  `ColorMapper` and, for `document_code`, the loaded `ColorCodebook`.
- `ChanceFloorUseCase` receives the dataset adapter that `_setup_dataset` builds.

Tests inject stubs: a `ColorMapper` stub that returns fixed `LabColor`s, an embedding adapter mock,
and an in-memory dataset repository. No real torch mapper is constructed, which avoids the
global-RNG leak and the config-seed gotcha.

## Task List

Each numbered commit is a tree snapshot gated with the full `tox` gate in a clean worktree
(`git read-tree --reset -u`, `git clean -fdqx`, `tox -r`). New files are `git add -N`'d first so
that semgrep scans them. Each task inside a commit is written tests-first: watch the new tests
fail, then implement.

0. [ ] **Baseline.**
   - Branch `044-control-rows-and-chance-floors` from `main`.
   - Run the full `tox` gate and record the test count, with and without `artifacts/`.
   - Copy the committed `reports/eval_results.md` and `reports/documents_authorship.md` to
     scratch, for the must-not-move diffs.

**Commit 1: domain, application and infrastructure (carries the spec pair).**

1. [ ] domain: `ChanceFloor` with `from_labels`. Tests in
   `tests/colors_of_meaning/domain/model/test_chance_floor.py`, each one assertion:
   - the accuracy is 1/C when every query label occurs, and the occurring share over C when one
     does not;
   - the majority-class accuracy, including the lowest-label tie rule;
   - hit@k and MRR on a hand-computed case (N = 4, n = 2: hit@1 = 1/2; MRR@2 = 1·(2/4) +
     (1/2)·(2/4)·(2/3) = 2/3);
   - the exhaustive oracle: an inline enumeration of all orderings for every label multiset with
     N ≤ 6 over two or three labels, D ∈ {1, 3, 10};
   - k > N is capped at N;
   - a query label absent from the references gives 0 recall and MRR;
   - empty references, empty queries, empty `k_values` and k ≤ 0 each raise `ValueError`.
2. [ ] domain: the port default and the result field.
   - In the new `tests/colors_of_meaning/domain/service/test_classifier.py`,
     `Classifier.representation_bits_per_document` returns `None` on a minimal concrete subclass.
   - `EvaluationResult.representation_bits_per_document` defaults to `None` and rejects negatives.
3. [ ] application: `EvaluateUseCase` attaches the classifier's value.
   - **New tests:**
     - a mock classifier returning 25.0 gives a result carrying 25.0;
     - one returning `None` gives `None`;
     - `bits_per_token` still passes through.
   - **Existing tests in the same commit.** Thirteen tests drive `EvaluateUseCase` with a bare
     `Mock()` classifier, whose new method would return a `Mock` and fail the non-negative check.
     Set `representation_bits_per_document.return_value = None` on:
     - the `mock_classifier` fixture in `test_evaluate_use_case.py` (9 tests);
     - the three `TestEvaluateContract` classifiers in `test_use_case_contracts.py`
       (`:97`, `:118`, `:146`);
     - the classifier in `test_ablation_sweep_use_case.py:67`.

     `Mock(spec=Classifier)` alone does not help, because the method is not abstract. Before
     gating, grep for every other `EvaluateUseCase(` in tests and do the same wherever the
     classifier is a bare mock.
4. [ ] application: `ChanceFloorUseCase`, tested in the new `test_chance_floor_use_case.py`.
   - It calls `get_samples` for train and test with the given `max_samples` and seed.
   - It returns `ChanceFloor.from_labels` of their labels.
   - It logs a `correlation_id`, checked through the record's `vars()` as the repository does.
5. [ ] infrastructure: `representation_bits_per_document` on `ColorHistogramRetrievalCore`
   (delegated to by `ColorHistogramClassifier`) and on `HNSWClassifier`.
   - The colour value is log2(64) × the mean on a 64-bin grid, with stub embeddings giving 1- and
     3-sentence documents.
   - The HNSW value is 32 × dimension, with the same mocked `encode_batch` the existing tests use.
   - Each raises `RuntimeError` before `fit`.
6. [ ] infrastructure: `DocumentColorRetrievalCore`, `DocumentColorClassifier` and
   `DocumentColorRetriever`.
   - **Core.**
     - It calls `encode_batch` once per `fit` with all texts, not per sentence.
     - Lab coordinates are the mapper stub's colours rounded through float32.
     - Code coordinates are the codebook's float64 palette colours, and the stored codes equal
       `quantize_batch`.
     - Chunked distances equal an unchunked inline reference (`np.linalg.norm` over broadcast
       differences) for a chunk size smaller than the query count.
     - Bits are 96 for Lab and 6 for a 64-bin grid.
     - It raises before `fit`.
   - **EMD identity oracle.** The `document_code` distance between two documents equals
     `WassersteinDistanceCalculator(codebook).compute_distance` of the one-hot `ColoredDocument`s,
     within 1e-12.
     - It runs over every pair of a fixed spread of codes on a real
       `ColorCodebook.create_uniform_grid(4)`: 0, 5, 17, 22, 34, 39, 51 and 63. These span every
       lightness level, so the float32 rounding the test guards against would fail it.
   - **Classifier.**
     - The nearest label wins.
     - Tie-inclusive: six references at distance 0 with labels {1,1,1,0,0,0}; k = 5 still counts
       all six.
     - Equidistant palette colours vote together. Two references whose distances differ only by
       float rounding (< 1e-9) both vote.
     - A label tie is broken by summed distance, then by the lower label.
     - **Order independence.**
       - Two labels with three voters each, at distances [0.1, 0.2, 0.3] and [0.3, 0.2, 0.1],
         under both reference orders, give the same prediction. A sequential `np.sum` would fail
         this.
       - Predictions are identical when the references are permuted. This is a deterministic
         permutation, not RNG.
     - Fewer references than k means they all vote.
     - It raises before `fit`.
   - **Retriever.**
     - It returns k pairs sorted by distance.
     - Equal distances keep reference order.
     - It caps at N.
     - It raises before `fit`.
7. [ ] application: the floor against the reports' metric, in
   `test_retrieval_evaluate_use_case.py`, which already imports infrastructure.
   - For each of the 120 orderings of five references labelled {0, 0, 1, 1, 2}, a stub
     `Retriever` returns that ordering.
   - `RetrievalEvaluateUseCase` scores it with the real `SklearnMetricsCalculator` and
     `k_values` [1, 3], so the use case's own search depth does the truncation.
   - The averages over orderings equal `ChanceFloor.from_labels` within 1e-12, one test for MRR
     and one for recall@k.
8. [ ] architecture: in `test_synesthetic_architecture.py`:
   - `DocumentColorRetriever` implements `Retriever`;
   - `DocumentColorClassifier` implements `Classifier`;
   - `domain.model.chance_floor` imports only the standard library. Use the `.should` predicate
     pattern, because `should_not_import` is vacuous for external packages.
9. [ ] Gate commit 1's tree.

**Commit 2: `eval_suite` reports controls, chance rows and measured bits.**

10. [ ] application: in `test_evaluation_suite_use_case.py`:
    - update the cell fixture (no `bits_per_token`);
    - update the execute-forwarding tests;
    - update the log-payload test, whose payload now carries `representation_bits_per_document`
      from the result.

    Then make the change.
11. [ ] interface: in `test_eval_suite.py`:
    - **Fixtures.**
      - `_evaluated_cell`, `_retrieval_evaluated_cell` and `_tfidf_skipped_cell` (`:35-44`,
        `:56-68`, `:71-86`) drop `bits_per_token=` and set
        `representation_bits_per_document` on their `EvaluationResult`s instead.
      - `_ranking_statements` (`:104-106`) keys on "Color rows shortlist" instead of "re-ranked".
        Check that no other header line contains that key.
    - **Call sites.** `:95`, `:361`, `:369`, `:374` and `:379` pass floors to `_result_rows`,
      `_print_table` and `_write_report`.
    - **Replaced tests.** The bits-map tests (`:149-162`) and the `n/a` bits test (`:340-343`)
      become row tests:
      - a result with 25.1 renders `25.1`;
      - one with 12.0 renders `12`;
      - `None` renders `n/a`.
    - **Methods.**
      - `DEFAULT_METHODS` includes both controls.
      - `document_color` is retrieval-capable and `document_code` is not.
      - `_build_classifier` builds a `DocumentColorClassifier` for each control: core codebook
        `None` for `document_color`, the loaded codebook for `document_code`.
      - `_build_retriever` builds a `DocumentColorRetriever` for `document_color` and raises for
        `document_code`.
    - **Distance column.**
      - `euclidean` for both controls and `cosine` for `hnsw`.
      - `tfidf` stays `n/a`, so the parametrised `:308-312` drops `hnsw`.
    - **Header.**
      - The `bits/doc` column header.
      - The new pinned ranking sentences for `wasserstein` and `jensen_shannon` (`:314-333`).
      - The vote, control, chance and bits definitions, all above the provenance line.
    - **Chance rows.**
      - One chance row per dataset, after its method rows.
      - Its `n/a` cells, and its floors only when retrieval is reported.
      - The majority-class line in the results note.
    - **Composition.**
      - `_chance_floors` calls the use case with the dataset's budget, the seed and `k_values`.
      - `main` writes chance rows. Patch `_setup_dataset` to an in-memory repository both in
        `_run_main` and in the standalone retrieval-factory test at `:456-476`, so no real
        dataset adapter is built.
    - **Reproduce.** The `:296-306` string, if the defaults change what it prints.
12. [ ] interface: implement `eval_suite.py` as in Layer Changes.
13. [ ] Gate commit 2's tree.

**Commit 3: `authorship` reports controls and honours `--distance`.**

14. [ ] domain and application: rename the `AuthorshipHeldOut` field, and drop the bits mapping
    from `AuthorshipReportUseCase`.
    - Update `test_authorship_report.py:37` and `test_authorship_report_use_case.py:47,74-92`.
    - The bits now come from the evaluator's result.
15. [ ] interface: in `test_authorship.py`:
    - **Replaced.** `:65-77`: `_bits_per_token` is gone. `_format_bits` covers `None` → "—",
      `12.0` → "12" and `78.1` → "78.1".
    - **Distance.**
      - `--distance wasserstein` builds `WassersteinDistanceCalculator` for the held-out colour
        row.
      - `jensen_shannon` builds `JensenShannonDistanceCalculator` with the config's epsilon.
      - The scaling sweep's calculator stays Jensen-Shannon under `--distance wasserstein`.
    - **Methods.** The default methods; `document_color`, `document_code` and `hnsw` build the
      right classifiers.
    - **Table.** The held-out header reads `bits/doc`, and the chance row is unchanged
      (`:176-177`).
    - **Prose.**
      - No "training, evaluating", no "This report trains" and no "keeps every word".
      - The shortlist sentence names the distance from args.
      - The vote, control, truncation, classifier-family, 22-work, sweep-distance and projector
        sentences are present.
      - The t-SNE caption has no "settle into".
16. [ ] interface: implement `authorship.py` as in Layer Changes.
17. [ ] Gate commit 3's tree.

**Commit 4: regenerate the two reports at the committed budgets.**

18. [ ] `bin/generate`: add the two controls to the `eval-suite` stage's `--methods`.
19. [ ] Run `./bin/generate --only eval-suite`, then `./bin/generate --only authorship`. Run them
    one after the other, because parallel runs inflate the seconds column. Record the wall-clock
    time of each.
20. [ ] **Must-not-move checks**, with a script diff against the scratch copies:
    - every colour, TF-IDF and HNSW accuracy, macro-F1, MRR and recall@k cell in
      `eval_results.md` is unchanged;
    - the authorship colour, TF-IDF, chance and scaling rows are unchanged;
    - `reports/data/authorship_scaling.json` is untouched.

    If any of these move, stop and diagnose before going on.
21. [ ] **Sanity checks against the SPEC Evidence**, which measured this spec's exact vote rule:
    - The control rows should read as follows. Any gap above 0.1 points means the implementation
      differs from the measured rule; diagnose it before going on.

      | Control | AG News | IMDB | 20 Newsgroups | Authorship |
      |---|---|---|---|---|
      | `document_color` | 0.8175 | 0.5267 | 0.1633 | 0.1220 |
      | `document_code` | 0.8157 | 0.5383 | 0.1450 | 0.1470 |

    - The chance rows equal the SPEC table to four decimals.
    - The colour `bits/doc` reads ~25.1 / 180.5 / 246.2 / ~78.
22. [ ] Revert any figure or file whose only change is a library version stamp (the
    `report-regeneration-churn` note). Gate commit 4's tree.

**Commit 5: raise the IMDB and 20 Newsgroups budgets (Decision 11; skipped if it is declined).**

23. [ ] `bin/generate`'s `eval-suite` stage `--budgets` becomes `4000 4000 4000`. Regenerate with
    `./bin/generate --only eval-suite` and record the time.
24. [ ] Check the result:
    - every AG News accuracy, macro-F1, bits/doc, MRR and recall cell, and its chance row, equals
      commit 4's report (the seconds column is allowed to change);
    - the IMDB and 20 Newsgroups chance rows match `ChanceFloor` on the new samples.

    Gate commit 5's tree.

**Commit 6: docs, guards and ROADMAP.**

25. [ ] tests: add the doc guards to `test_docs_claims_consistency.py`, scoped to README.MD,
    `docs/design.md` and `docs/cli.md`, each with whitespace normalised (`" ".join(text.split())`):
    - README has none of the four retired phrases;
    - design.md has no "matched bit budgets";
    - all three contain "shortlist".

    Watch them fail on today's text.
26. [ ] README:
    - the five sentences and the twins listed in the SPEC;
    - the confound paragraph;
    - the new table, written from the final report;
    - ρ (Decision 9);
    - the authorship paragraph;
    - the scaling sentence;
    - the Gallery caption;
    - the checkpoint-dependence Limitations bullet;
    - the different-votes note wherever the one-code row sits beside the histogram.

    Apply Decision 10's wording rule from the final report's accuracies and test sizes. Keep the
    literal `1024:1` (pinned by `test_synesthetic_config.py:677-680`), `384`, `133 works` and
    `reports/structure_objective.md`. Avoid writing the retired phrases even in corrective form,
    because the guards match substrings. Under Decision 11, README:348's command shows the new
    budgets.
27. [ ] `docs/design.md` and `docs/cli.md`:
    - the twins listed in the SPEC, including the ports table and the ρ bullet;
    - the `eval_suite` and `authorship` flag lists and budgets;
    - the retrieval-floor sentence.

    Keep `Wasserstein-1`, and do not use "sliced" (existing guards).
28. [ ] **Cell-for-cell check.** A scratch script parses the README table and the final
    `eval_results.md` and asserts they agree after rounding. It also recomputes every "not
    distinguishable" claim's margin.
29. [ ] ROADMAP: a `044` paragraph after `043`'s.
30. [ ] Gate commit 6's tree. Then reproduce CI by re-running the gate with `artifacts/` and
    `documents/` hidden (4 skipped, as CI sees it).

**After the commits.**

31. [ ] Fact-check the commit messages, the README, `docs/` and the SPEC against the reports and
    code with a review workflow, as for spec 043. Fix what it finds, and rebuild the affected trees
    before pushing.
32. [ ] Add a "Verification of the implementation" section to SPEC.md with:
    - per-commit test counts;
    - the must-not-move diff results;
    - the regeneration times;
    - the measured control values.

    It goes into the last commit's tree.
33. [ ] Commit, push and open the PR only on the user's go-ahead.

### Acceptance-criteria coverage

| SPEC section | Tasks |
|---|---|
| Chance floors | 1, 4, 7, 11, 12, 15, 20, 21, 24 |
| Document-level colour controls | 6, 8, 11, 12, 15, 16, 18 |
| Full-embedding control | 11, 12, 15, 16 |
| Votes | 11, 12, 15, 16 |
| Bits per document | 2, 3, 5, 10, 11, 12, 14, 15, 16, 21 |
| Shortlist disclosure | 11, 12, 15, 16, 26, 27 |
| Authorship report | 14, 15, 16 |
| Committed numbers that must not move | 0, 20 |
| README and docs | 25–29 |
| Gate | 9, 13, 17, 22, 24, 30 |

## Testing Strategy

- One logical assertion per test, named `test_should_<behaviour>_when_<condition>`. Use assertpy
  for entity tests, and plain `assert` or `pytest.raises` for numerical ones.
- **Exact oracles over mocks.**
  - The chance floor is pinned by exhaustive enumeration, inline and through
    `RetrievalEvaluateUseCase` with the real `SklearnMetricsCalculator`.
  - The code control's distance is pinned against the real `WassersteinDistanceCalculator` and a
    real uniform grid, over codes that span every lightness level.
  - Chunked distances are pinned against an inline unchunked reference.
  - No float32 result is pinned bit-exactly.
- **Order independence.** The tie-inclusive vote gets a deterministic-permutation test and an
  equal-multiset summation test.
- **Isolation.**
  - Embedding adapters are mocks that return fixed vectors; the mapper is a stub `ColorMapper`.
  - Datasets come from in-memory repositories.
  - No network, no model download, no `torch.manual_seed`.
- **Architecture.** pytest-archon rules for the new retriever and classifier, and for the domain
  module's imports.
- **Complexity.**
  - The two `_build_classifier` dispatchers stay at A(5) at most, with one branch for both
    controls.
  - Keep each test grade A: lift comprehension filters into helpers, as xenon also scans tests.
- **Types.** The new methods narrow every `Optional` (`histogram_dim`, `color_sequence`,
  `dimension`) before arithmetic, for mypy's strict mode.
- **Verification.** Verify with `tox`, never bare `pytest`. During iteration, use the tox venv
  directly with `PYTHONPATH=src` and a non-editable reinstall for mypy, then run the real gate.
- **Target.** 100% line and branch coverage, `-W error`, `--random-order`.

## Observability Plan

- `ChanceFloorUseCase` logs `Computed chance floor` at INFO with `correlation_id`, `dataset`,
  `reference_count`, `query_count`, `accuracy`, `majority_class_accuracy`, `mrr` and
  `recall_at_k`.
- The `EvaluationSuiteUseCase` cell log keeps its correlation id and swaps `bits_per_token` for
  `representation_bits_per_document`.
- There is no metrics or tracing infrastructure, and none is added.

## Risks and Mitigations

- **Regeneration time.** About 50 minutes for `eval_suite` at the committed budgets. Roughly 2–3
  hours more at Decision 11's budgets (INFERRED). About 30 minutes for `authorship`, which needs
  the local `documents/` corpus.
  → Run each in the background with a completion notification. Don't poll.
- **Control values differ from the Evidence.** The Evidence measured this exact rule on the same
  embeddings, so a gap above 0.1 points means an implementation difference.
  → Task 21 stops and diagnoses. The README is written from the final reports, never from the
  SPEC's tables.
- **A verdict changes at the new budgets.** At 4,000 queries the 20 Newsgroups code row's
  3.3-point deficit may exceed the margin. IMDB's 3.3-point lead over chance would also exceed
  its margin.
  → The README says so. The rewording follows the numbers; the SPEC's replacement wording is
  intent, not text.
- **Must-not-move cells move.** Possible causes: a library-lock drift since the reports were
  generated, or a change to `EvaluateUseCase` reaching the shared path.
  → Task 20 stops the work. The investigation already reproduced every committed value on today's
  lock, so a move means a bug in this change.
- **Hidden callers break.** Some tests may use bare `Mock()` classifiers or old signatures that
  the review did not list.
  → Task 3 greps every `EvaluateUseCase(` in tests. Every tree is gated before it becomes a
  commit.
- **Archon or semgrep surprises.**
  - Semgrep skips untracked files: `git add -N` new files before gating.
  - Semgrep flags `execute(x+y)`: extract a variable.
  - An empty archon `.match()` hard-fails.
- **The test-count arithmetic in the per-commit messages drifts.**
  → Take counts from each tree's gate log, not from arithmetic.
- **`methods` defaults change what README:348's short command produces.** It now writes the full
  table with controls, which is the intent. The report's Reproduce line prints `--methods`
  explicitly, so the two stay consistent.
- **The doc guards flag the SPEC or PLAN.** The term lists are scoped to README.MD and `docs/`,
  never `.specs/`.
