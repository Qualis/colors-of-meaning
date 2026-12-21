# Plan: Test the colour axes against independent signals

## Implementation Strategy

Replace the interpretability evaluation, keep every shipped model, and rewrite the claims from
the regenerated report.

- **Measure, don't retrain.** The shipped IMDB projector is scored as it is. Two new projectors,
  trained by the same recipe on AG News and 20 Newsgroups, exist only so hue can meet a topic
  label. They are git-ignored artifacts that `bin/generate` trains, as it trains the others.
- **One harness for every axis.** An axis is scored against a signal by one estimator, which also
  scores the same statistic for 50 untrained networks, two label-free PCA projections and a
  full-embedding probe, and bootstraps the paired intervals. The report states three facts per
  claimed row and no verdict word.
- **Signals are independent by construction.** Topic labels come only from topic corpora,
  sentiment only from IMDB, concreteness from the Glasgow Norms. The placeholder lexicon is still
  scored, labelled as the training proxy, and never used for a claim.
- **Files.** Edit `interpretability_report.py`, `interpretability_evaluator.py`,
  `evaluate_interpretability_use_case.py`, `sklearn_interpretability_evaluator.py`,
  `interpretability.py`, `train.py`, `compass.py` and the renderer in place. Rename the
  placeholder module, its test and the resource with `git mv`. New files are the ones no
  existing module can hold: the association request, the references port and adapter, the
  Glasgow adapter and its test, two topic configs, and test fixtures.

## Layer Changes

### Domain Layer (`src/colors_of_meaning/domain/`)

`model/interpretability_report.py`, rewritten:

- Constants for the axes (`hue`, `lightness`, `chroma`) and signals (`topic`, `sentiment`,
  `concreteness`, `placeholder concreteness`, `length`); `SPECIFICITY_RIVALS = (sentiment,
  concreteness, length)`.
- `ConfidenceInterval(low, high)`: rejects `low > high` and non-finite bounds.
- `AxisAssociation(axis, signal, dataset, statistic, score, interval, untrained_upper,
  label_free_reference, reference_difference_interval, full_embedding_reference)`:
  - the claimed score keeps its sign (every claimed row claims a positive association);
    `untrained_upper` and `label_free_reference` are absolute values;
  - `reference_difference = score - label_free_reference`;
  - `above_untrained_networks = interval.low > untrained_upper`;
  - `beyond_label_free_reference = reference_difference_interval.low > 0.0`;
  - rejects an unknown axis or signal, a score outside [−1, 1], and a negative untrained upper
    bound or label-free reference.
- `AxisSpecificity(axis, dataset, claimed_signal, associations: Mapping[str, float])` stores signed
  associations. `is_specific` is true when `abs(associations[claimed])` exceeds the absolute
  association of every other signal in `SPECIFICITY_RIVALS`. It rejects a mapping that lacks the
  claimed signal or any rival, so the fact cannot pass by omission.
- `AxisSpread(axis, dataset, standard_deviation, fifth_percentile, ninety_fifth_percentile)`.
- `InterpretabilityReport(claimed, diagnostics, specificity, spreads, occupied_hue_bins)` with
  `specificity_for(axis)`.
- `InterpretabilityScores`, `InterpretabilityThresholds`, `INTERPRETABILITY_AXES`,
  `falsified_axes` and `is_validated` are deleted.

`model/association_request.py`, new: `AssociationRequest(axis, signal, dataset, colours,
untrained_colours, label_free_colours, full_embedding_prediction, signal_values)`. It rejects
mismatched lengths and empty untrained or label-free sets, so the estimator never sees them.

`service/interpretability_evaluator.py`, rewritten as `AxisAssociationEstimator(ABC)`:

- `score(axis, colours, signal_values) -> float`;
- `estimate(request) -> AxisAssociation`;
- `spread(axis, dataset, colours) -> AxisSpread`;
- `occupied_hue_bins(colours) -> int`.

`service/interpretability_references.py`, new `InterpretabilityReferences(ABC)`:

- `label_free_projections(train_embeddings, embeddings) -> List[List[LabColor]]`;
- `full_embedding_prediction(train_embeddings, train_signal, embeddings, kind) -> List[float]`,
  where `kind` is `binary`, `continuous` or `categorical`.

The domain stays free of scikit-learn and scipy, as the architecture tests require.

### Application Layer (`src/colors_of_meaning/application/`)

`use_case/evaluate_interpretability_use_case.py`, rewritten:

- `InterpretabilityCorpus(name, mapper, train_samples, test_samples)`, a frozen dataclass.
- `EvaluateInterpretabilityUseCase(embedding_adapter, estimator, references,
  concreteness_lexicon, placeholder_lexicon, untrained_mapper_factory: Callable[[int],
  ColorMapper], null_seeds)`.
- `execute(sentiment_corpus, topic_corpora) -> InterpretabilityReport`:
  1. Embed each corpus's train and test texts once.
  2. Build the untrained mappers once (`factory(seed)` for `seed in range(null_seeds)`) and map
     each test set through them.
  3. Sentiment corpus: claimed rows lightness ↔ sentiment and chroma ↔ concreteness; diagnostic
     row hue ↔ sentiment; specificity for lightness and chroma against sentiment, concreteness,
     placeholder concreteness and length; spreads for lightness and chroma; occupied hue bins.
  4. Each topic corpus: claimed row hue ↔ topic.
  5. Log one event per row and one summary, each with a `correlation_id`.
- Signals: labels as floats for sentiment, ints for topic; `concreteness_lexicon.score(text)`;
  `placeholder_lexicon.score(text)`; `float(len(text.split()))` for length.
- Full-embedding predictions: `binary` for sentiment rows, `continuous` (Glasgow scores of the
  training texts) for the chroma row, `categorical` for every hue row.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

`evaluation/sklearn_interpretability_evaluator.py`, rewritten to implement
`AxisAssociationEstimator(num_hue_bins, bootstrap_resamples, seed)`:

- Axis values: hue bin `min(floor((atan2(b, a) + π) / 2π · bins), bins − 1)`, lightness `L`,
  chroma `hypot(a, b)`.
- Statistic: hue → `adjusted_mutual_info_score(signal, bins)`; lightness or chroma → point-biserial
  when the signal has two distinct values, otherwise Spearman `.statistic`. Constant inputs score
  0.0 before scipy is called; a NaN becomes 0.0; correlations are clamped to [−1, 1].
- Full-embedding reference: hue rows score the predicted classes with AMI; other rows score the
  prediction with the row's statistic.
- `estimate`:
  1. Score the structured colours, each untrained set and each label-free set.
  2. `untrained_upper = numpy.percentile(|untrained scores|, 97.5)`.
  3. Choose the label-free set with the larger absolute score on the full sample.
  4. Create `numpy.random.default_rng(seed)` afresh inside this call, so each row's resamples are
     independent of evaluation order. Draw `bootstrap_resamples` index sets, each with
     `rng.integers(0, n, n)`; for each, score the structured colours (signed, `s_b`) and the chosen
     label-free set (`|r_b|`) on the same indices, and record `s_b` and `s_b − |r_b|`.
  5. Each bound is the 2.5th or 97.5th percentile of its bootstrap distribution minus that
     distribution's bias (bootstrap mean − full-sample estimate). This is the confirmation run's
     `bootstrap()` in `spec045/confirm/confirm.py`, with the difference left unfolded.
- `spread` and `occupied_hue_bins` from the same axis values.

`evaluation/sklearn_interpretability_references.py`, new `SklearnInterpretabilityReferences`:

- `label_free_projections`: `PCA(n_components=3, random_state=42)` fitted on the training
  embeddings, each component standardised by its training SD; returns the variance-order
  projection `(50 + 12.5·z₁, 25·z₂, 25·z₃)` and the top-two-hue projection `(50 + 12.5·z₃, 25·z₁,
  25·z₂)`, each through `LabColor.from_unclamped`.
- `full_embedding_prediction`: `LogisticRegression(max_iter=2000)` probability of the positive
  class (`binary`); `Ridge(alpha=1.0)` prediction (`continuous`);
  `LogisticRegression(max_iter=2000)` predicted class (`categorical`).

`ml/tsv_concreteness_lexicon.py` (renamed from `brysbaert_concreteness_lexicon.py` with
`git mv`): class `TsvConcretenessLexicon`, `DEFAULT_CONCRETENESS_RESOURCE =
"concreteness_placeholder.tsv"`. Behaviour unchanged.

`ml/glasgow_concreteness_lexicon.py`, new `GlasgowConcretenessLexicon(path)`:

- Opens the file with `open(path, encoding="utf-8", newline="")` and reads it with
  `csv.reader(file)`; skips the two header rows, takes column 0 lower-cased and column 11 as a
  float, and skips entries containing `(` and rows whose value does not parse.
- Stores `1 + (value − 1) · 4 / 6`.
- `score(text)`: mean over `[a-z]+` tokens of the lower-cased text found in the table, else 3.0.
  The tokenizer and neutral value are shared with the TSV adapter through a small module-level
  helper in `tsv_concreteness_lexicon.py`.

`ml/color_mapper_factory.py`, `ml/structured_pytorch_color_mapper.py`: import the renamed class.

`visualization/matplotlib_figure_renderer.py`: panel titles `Lightness`, `Chroma`, `Hue (deg)`.

`resources/concreteness_norms.tsv` → `resources/concreteness_placeholder.tsv` (`git mv`).

### Interface Layer (`src/colors_of_meaning/interface/`)

`cli/interpretability.py`, rewritten:

- `InterpretabilityArgs`: `config`, `structured_model`, `topic_datasets: List[Literal["ag_news",
  "newsgroups"]]`, `topic_models: List[str]`, `concreteness_norms`, `max_samples: int = 4000`,
  `null_seeds: int = 50`, `bootstrap_resamples: int = 1000`, `output_path`.
- Rejects `topic_datasets` and `topic_models` of different lengths before loading anything.
- Builds the sentiment corpus from IMDB (train: `config.dataset.max_samples`; test:
  `max_samples`; seed `config.training.seed`) and one corpus per topic dataset the same way.
- Untrained factory: `create_color_mapper("structured", replace(config,
  training=replace(config.training, seed=seed)))`.
- Report writer, in this order: title; method prose (signals, the 256 word-piece window against
  whole-review signals, statistics, untrained null, label-free reference, full-embedding reference
  and why it is not a ceiling for hue, bias-corrected intervals, the three facts and the sign
  rule, one training seed per projector, which projector each row scores); the Glasgow citation
  and licence line; provenance; the claimed-axes table; the diagnostic table; the specificity
  table; the spread line; Reproduce.
- Number formats: scores, differences and specificity to four decimals; intervals, untrained
  percentiles and references to three; spreads to one; hue bins as `14 of 16`; facts as `yes` /
  `no` / `n/a`.

`cli/train.py`:

- In `_load_training_data`, a structured mapper with `--source dataset` loads the configured
  dataset through `_load_supervised_data` and passes the labels as sentiment only when
  `sentiment_source: labels`. The `_load_texts_from_file` branch remains for the unconstrained
  mapper.
- The dataset map key `20newsgroups` becomes `newsgroups`.

`cli/compass.py`: the report prose drops "so lightness tracks sentiment, chroma tracks
concreteness, and hue tracks topic" and points to `reports/interpretability.md`.

### Shared Layer (`src/colors_of_meaning/shared/`)

`synesthetic_config.py`: `concreteness_resource` defaults to `concreteness_placeholder.tsv`.

### Outside `src/`

- `configs/interpretability.yaml`, `configs/interpretability_ag_news.yaml`,
  `configs/interpretability_newsgroups.yaml`: `concreteness_resource:
  concreteness_placeholder.tsv` (commit 2).
- `configs/interpretability_ag_news.yaml`, `configs/interpretability_newsgroups.yaml`: copies of
  `configs/interpretability.yaml` with `dataset.name` set and `sentiment_source: none` (commit 1).
- `tox.ini`: the `interpretability` description stops saying "against a negative control".
- `bin/generate`:
  - constants `GLASGOW_NORMS="artifacts/lexicons/glasgow_norms.csv"`,
    `GLASGOW_NORMS_URL="https://static-content.springer.com/esm/art%3A10.3758%2Fs13428-018-1099-3/MediaObjects/13428_2018_1099_MOESM2_ESM.csv"`,
    `GLASGOW_NORMS_SHA256="30d7776eed9219767f8a6aabdf95d7120cd050ddeab431acef13d435807bbc39"`,
    `TOPIC_DATASETS=(ag_news newsgroups)`;
  - `fetch_concreteness_norms`, which fits `set -euo pipefail` and `--dry-run`:
    1. if the file exists and its digest (`sha256sum "${GLASGOW_NORMS}" | cut -d' ' -f1`, computed
       inside an `if`, not through `run`) equals the pinned sum, reuse it;
    2. otherwise `run mkdir -p artifacts/lexicons` and `run curl -fsSL --proto '=https' -o
       "${GLASGOW_NORMS}.download" "${GLASGOW_NORMS_URL}"`;
    3. unless `DRY_RUN` is true, compute the download's digest; on a mismatch print the expected
       and actual sums to stderr, remove the download and exit 1; otherwise move it into place
       and print the verified sum;
  - `train_topic_structured_projector <name>`: `needs_training` on
    `artifacts/models/structured_<name>.pth` and `interpretability_<name>_codebook`, then `tox -e
    train` with `configs/interpretability_<name>.yaml`;
  - `stage_models` trains both topic projectors;
  - `stage_interpretability` fetches the norms, trains any missing topic projector, then runs the
    command in the SPEC's CLI Impact.

## Dependency Injection

The CLI composes the graph as every CLI does; no Lagom registration changes. The use case
receives the estimator, references, both lexicons and the untrained-mapper factory through its
constructor, so tests replace each with a stub.

## Commits

Each commit's tree is snapshotted with a temporary index, gated with `tox -r` in a clean worktree
without `artifacts/` and `documents/`, and committed only after the gate passes.

1. **`fix(train): train the structured mapper on its configured dataset`** — `train.py`, its tests,
   the two topic configs, and two tests added to
   `tests/colors_of_meaning/shared/test_synesthetic_config.py`, reading the committed files from
   the repository root as `test_configuration.py` reads `configs/base.yaml`: the three `configs/interpretability*.yaml` are identical apart from `dataset.name` and
   `structured_mapper.sentiment_source`, and each names a concreteness resource that
   `get_resource_path` resolves.
2. **`refactor(lexicon): name the placeholder and add the Glasgow norms adapter`** — the rename
   (module, class, resource, config default, all three `configs/interpretability*.yaml`, factory,
   mapper, CLI import) and the tests it breaks: `git mv` of
   `test_brysbaert_concreteness_lexicon.py` to `test_tsv_concreteness_lexicon.py` with its import,
   class and patch path; the resource string in `test_color_mapper_factory.py`:31,
   `test_train.py`:197 and :222 and `test_synesthetic_config.py`:338; and the patch target in
   `test_interpretability.py`:83, which commit 3 rewrites anyway. Then `GlasgowConcretenessLexicon`,
   its fixture and tests.
3. **`feat(interpretability): score each axis against an independent signal`** — domain model,
   request, ports, both infrastructure adapters, the use case, the CLI and report writer, the
   `tox.ini` description, and their tests.
4. **`feat(compass): stop asserting axis meanings in the compass`** — `compass.py` prose, renderer
   panel titles, their tests.
5. **`docs(reports): regenerate interpretability and the compass`** — `bin/generate`,
   `reports/interpretability.md`, `reports/story_compass.md`, `reports/figures/story_compass.png`.
6. **`docs: state what each colour axis is shown to carry`** — `README.MD`, `docs/design.md`
   (including the ports table rows for `AxisAssociationEstimator`, `InterpretabilityReferences`
   and both lexicon adapters), `docs/cli.md`, `.specs/ROADMAP.md`, the guard tests, the SPEC's
   verification section, and `.claude/CLAUDE.md` only if Decision 12 is approved.

## Task List

1. [ ] tests then interface: structured mapper loads the configured dataset; `newsgroups` key;
       existing file-path tests narrowed to the unconstrained mapper.
2. [ ] tests then configs: the two config tests (red until the topic configs exist), then the
       two topic configs.
3. [ ] tests then infrastructure: `git mv` the placeholder module, its test and the resource;
       rename the class and every import; the shared default and the three config values; the
       test edits listed under commit 2; a check that `git diff -M100% --name-status main` shows
       the resource as a pure rename.
4. [ ] tests then infrastructure: `GlasgowConcretenessLexicon` on a fixture CSV with two header
       rows, a sense-disambiguated entry, a mixed-case word, a non-numeric value and a word absent
       from the text.
5. [ ] tests then domain: `ConfidenceInterval`, `AxisAssociation` facts at, just above and just
       below each boundary and with a negative score, `AxisSpecificity` with and without the
       placeholder as the largest association and with a missing rival, `AssociationRequest`
       validation, report lookup.
6. [ ] tests then infrastructure: the estimator's statistics on hand-computed inputs, the
       untrained percentile, the stronger label-free choice, the bias-corrected interval on a
       deliberately biased statistic, paired indices, identical intervals from two `estimate`
       calls on one instance, constant-input guards.
7. [ ] tests then infrastructure: the references' two projections (axis assignment and scale) and
       the three prediction kinds on small separable data that converge without warnings.
8. [ ] tests then application: the use case with stubs — topic rows get topic labels, sentiment
       rows get sentiment labels, no label reaches two signals, length is the whitespace token
       count, untrained mappers are built once per seed, each corpus is embedded once per split,
       rows and logs carry the right names.
9. [ ] tests then interface: the CLI wiring, length validation, report sections, number formats,
       facts, the Reproduce line that round-trips every flag, and the absence of VALIDATED.
10. [ ] tests then interface and infrastructure: compass prose and panel titles.
11. [ ] scripts: `bin/generate` fetch, verify, train and stage; `--dry-run` prints the `mkdir`,
        `curl`, `train` and `interpretability` lines and skips verification; a run with a
        corrupted `artifacts/lexicons/glasgow_norms.csv` re-downloads it.
12. [ ] regenerate: `./bin/generate --only compass`, then `--only interpretability`; run the
        checks under Verification.
13. [ ] tests then docs: the guards on `_normalised` text (red against today's docs), then README,
        design, CLI reference and ROADMAP; SPEC verification section.

## Acceptance Criteria Coverage

| SPEC section | Tasks |
|---|---|
| Signals | 4, 8 |
| Statistics and intervals | 6 |
| Controls and references | 6, 7, 8 |
| Verdict facts | 5, 9 |
| The committed report | 9, 12 |
| Training path | 1, 2 |
| Lexicons | 3, 4, 11 |
| Compass and figures | 10, 12 |
| Committed numbers that must not move | 12 |
| README and docs | 13 |
| Gate | every commit |

## Testing Strategy

- One assertion per test, `test_should_<behaviour>_when_<condition>`, `assert_that` for domain
  entities; plain `assert` and `pytest.raises` for the numeric adapters.
- **Tests that must be able to fail.** Before commit 3 is snapshotted, each of these mutants is
  applied by hand and must fail at least one test; the result goes into the SPEC:
  - the use case passes the sentiment label as the topic signal (the original defect);
  - NMI instead of AMI;
  - the 95th instead of the 97.5th untrained percentile;
  - the weaker label-free projection chosen;
  - the plain percentile interval instead of the bias-corrected one;
  - one generator shared across rows instead of a fresh one per `estimate` call;
  - the difference folded as `|s_b| − |r_b|`, or a missing rival accepted;
  - `>=` instead of `>` in either fact;
  - the placeholder counted as a specificity rival;
  - the Glasgow value not rescaled, or sense-disambiguated entries kept;
  - one bootstrap resample set per side instead of paired indices.
- Statistics are checked against inline reference computations, not pinned floats, because
  float32 results drift across CPUs.
- No test downloads the norms or loads a real dataset or model; the embedder, mappers and
  references are stubbed in the use-case and CLI tests.
- Keep every test function at radon grade A; extract comprehension filters into helpers.
- Architecture tests already forbid scikit-learn and scipy in the domain; the new ports live in
  `domain/service` with ABCs.

## Verification of the regenerated reports

- `sha256sum artifacts/models/structured_projector.pth` before and after equals
  `399f18cb…f2f4`.
- `git status --short reports/` lists only `reports/interpretability.md`,
  `reports/story_compass.md` and `reports/figures/story_compass.png`.
- Every per-beat row of `reports/story_compass.md` is byte-identical to `main`'s; the figure is
  inspected by eye for changed titles only.
- A script compares the report's claimed, diagnostic, specificity and spread rows with the SPEC's
  expected values at the precision the SPEC gives each one: scores, differences and
  specificity to four decimals; intervals, untrained percentiles and references to three;
  spreads to one; hue bins exactly. A mismatch is investigated before anything is committed; if
  it is real, the SPEC's expected values and the README follow the report, and the SPEC records
  why.
- Running the README's reproduce command a second time rewrites the report byte for byte.

## Observability Plan

- One INFO event per scored row (`axis`, `signal`, `dataset`, `score`, `interval_low`,
  `interval_high`, `untrained_upper`, `label_free_reference`, `above_untrained_networks`,
  `beyond_label_free_reference`) and one summary event with the row count and each axis's
  specificity flag, each with a fresh `correlation_id`.
- The CLI keeps its startup event, now with the topic datasets, null seeds and resamples.
- No metrics or tracing (none exist in the project).

## Risks and Mitigations

- **Chroma's "above untrained networks" margin is narrow** (0.126 against 0.116). → The facts are
  reported as measured; if the implementation's value differs from the investigation's, the
  report and README follow it, and the SPEC records the difference.
- **Retrained topic projectors may differ from the investigation's by float noise**, moving a hue
  bin here and there. → Tolerances above; weights are compared to the investigation's checkpoints
  when available.
- **The publisher's URL moves or the file changes.** → The checksum stops the stage with both sums;
  `docs/cli.md` gives the URL, the SHA-256 and the path for placing a verified copy by hand.
- **`sha256sum` is GNU coreutils.** → The development VM and the builder image have it; the README
  already targets Linux for `bin/generate`.
- **`LogisticRegression` convergence warnings under `-W error` in tests.** → Test data is small and
  separable, with `max_iter=2000`.
- **The `train` behaviour change** surprises someone training a structured mapper from
  `--dataset-path`. → `docs/cli.md` states it, and the commit message names it.
- **Generated prose overclaims again.** → The guard tests cover the three docs; the report writer
  and compass prose have unit tests on their wording.
