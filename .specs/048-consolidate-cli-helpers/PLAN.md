# Plan: One dataset registry, one distance factory, an authoritative config

## Implementation Strategy

The work moves inside out: the config schema first, then a guard that parses every command
`bin/generate` runs, then the two infrastructure factories, then the CLI-side resolver, renderer
and readers, then each CLI onto them, then the console script, and last the regenerated reports
and the prose. Each commit leaves `tox` green and leaves `bin/generate` able to run: a commit
that renames a flag changes `bin/generate`, README and `docs/cli.md` in the same commit, and from
commit 2 on a suite test parses every `tox` call `bin/generate` would make against that commit's
`Args` types.

Committed reports are regenerated once, in commit 14, after every change that alters a reproduce
line or a number. Between commits 3 and 14, `story_compass.md`, `grounding_audit.md` and
`documents_authorship.md` still carry their old wording; no test reads those tokens in reports,
and the doc guard covers README and `docs/` only.

Commits are built as tree snapshots, gated one by one with the CI toolchain in a clean worktree
without `artifacts/` or `documents/`, and committed only after the owner has seen all of them,
as for spec 047.

New source files: `infrastructure/ml/distance_calculator_factory.py`,
`infrastructure/dataset/dataset_registry.py`, `interface/cli/flag_resolution.py` and
`interface/cli/reproduce_command.py`. New test files: one per new source file,
`tests/colors_of_meaning/interface/cli/conftest.py` (the real-config fixture) and
`tests/colors_of_meaning/test_bin_generate_commands.py`. Everything else is an edit.

## Layer Changes

### Domain Layer (`src/colors_of_meaning/domain/`)

No change.

### Application Layer (`src/colors_of_meaning/application/`)

- `use_case/evaluate_use_case.py`, `retrieval_evaluate_use_case.py`,
  `chance_floor_use_case.py`: constructor parameters `train_split: str = "train"` and
  `test_split: str = "test"`, used in place of the literals.
- `use_case/ablation_sweep_use_case.py`: takes `train_split` and `test_split` and passes them to
  the `EvaluateUseCase` it builds (`:71`); drops the `bits_per_token` parameter nothing reads.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

- `ml/distance_calculator_factory.py`: `create_distance_calculator(metric: DistanceMetric,
  codebook: ColorCodebook, distance_config: DistanceConfig) -> DistanceCalculator`, with
  `DEFAULT_SINKHORN_REGULARISATION = 1.0` and the error text in the SPEC.
- `ml/wasserstein_distance_calculator.py:49-50`: `metric_name()` returns `sinkhorn` when
  `_uses_entropic_regularisation`.
- `dataset/dataset_registry.py`: `DATASET_ADAPTERS: Mapping[DatasetName,
  Type[DatasetRepository]]`, `DATASET_DISPLAY_NAMES`, `create_dataset_repository(name)`,
  `DocumentCorpusOptions` (the six adapter arguments, with a resolved `paragraphs_per_work`) and
  `create_document_corpus(options)`.
- `ml/color_mapper_factory.py`: `load_color_mapper(mapper_type, config, model_path)`, which
  builds through `create_color_mapper` and loads the weights. The `None` guards at `:38` and
  `:58` go, because sections can no longer be `None`.
- `ml/pytorch_color_mapper.py:136`, `structured_pytorch_color_mapper.py:114`,
  `supervised_pytorch_color_mapper.py:83`: `min(config.training.batch_size, n)`.
- `ml/authorship_scaling_sweep.py`: takes `metric: DistanceMetric`, the frozen `DistanceConfig`,
  `train_split` and `test_split`; builds its calculator with the factory inside
  `_train_and_eval`; writes the metric into the manifest it saves.
- `persistence/json_authorship_scaling_repository.py`: the manifest's `distance` field, read and
  written; a manifest without it is malformed.
- `observability/json_logging.py`: `configure_logging(level, attach_main_logger=False)`, which
  attaches the same handler to the `__main__` logger, idempotently.

### Interface Layer (`src/colors_of_meaning/interface/`)

- `cli/flag_resolution.py`: `ConfigPath(path, fill_only=False)`, `FromConfig`, `SampleCap`,
  `ALL_SAMPLES = "all"`, and `resolve_flags(args, config) -> ResolvedRun[ArgsT]` (the effective
  config and the filled-in `Args`).
- `cli/reproduce_command.py`: `reproduce_command(env, args, execution_only=())`.
- `cli/codebook_loading.py`: `CodebookSpec`, `parse_codebook_spec(text)`,
  `build_codebook(spec, ...)`, `load_text_lines(path)` and `load_encoded_documents(path)`.
- `cli/entry_point.py`: `run_cli(main, args_type, args=None, prog=None)`.
- `cli/main.py`: the dispatcher.
- 20 CLI modules (all but `encode_lossless`, `decode_lossless` and `visualize_lossless`):
  helpers replaced.
- `api/main.py`: the factory, the config-built fallback, the size warning, the renamed startup
  log, the readiness log, the health checker's paths.

### Shared Layer (`src/colors_of_meaning/shared/`)

- `synesthetic_config.py`: frozen, self-validating sections with `default_factory`, the strict
  loader, `with_overrides`, the vocabularies, `ExperimentConfigurationError`.
- `configuration.py`: imports the error from `synesthetic_config.py`.

### Outside `src/`

- 12 YAMLs, `bin/generate`, `pyproject.toml`, `uv.lock`, README, `docs/cli.md`,
  `docs/design.md`, `.specs/ROADMAP.md`, the reports and data file in SPEC Decision 11, and
  `.claude/CLAUDE.md` if the owner approves (SPEC Decision 15).

## Dependency Injection

The API keeps `container[DistanceCalculator] = lambda: create_distance_calculator(
config.distance.metric, codebook, config.distance)`. No other registration changes.

## Commits

| # | Subject |
|---|---|
| 1 | `fix(config): load the experiment config strictly and validate every section` |
| 2 | `test(generate): parse every command bin/generate runs` |
| 3 | `feat(distances): build every colour-histogram distance in one factory` |
| 4 | `fix(api): build the query distance from the experiment config` |
| 5 | `feat(datasets): build every dataset and document corpus in one registry` |
| 6 | `feat(cli): let an explicit flag override the YAML and the YAML fill the rest` |
| 7 | `feat(cli): wire the compass, grounding and generation config sections` |
| 8 | `fix(training): draw the configured splits and mini-batch` |
| 9 | `fix(cli): load any projector type, codebook and input through shared helpers` |
| 10 | `fix(cli): seed visualize, check sweep axes early and report real bits per token` |
| 11 | `feat(cli): write every reproduce line with one renderer` |
| 12 | `fix(cli): log every CLI's start and its own events once` |
| 13 | `feat(cli): run every CLI through colors-of-meaning-cli` |
| 14 | `fix(generate): measure documents rate-distortion with the documents projector, and regenerate` |
| 15 | `docs: document the config rule, the distance vocabulary and the dispatcher` |

## Task List

Line numbers are at f4f75b1.

1. [ ] **Strict, self-validating config** (commit 1)
   - `shared/synesthetic_config.py`
     - `DistanceMetric`, `DatasetName`, `MapperType` and `SentimentSource` `Literal`s.
     - Every section a `frozen=True` dataclass whose `__post_init__` applies SPEC Decision 4's
       rule table, widening `int` to `float` with `object.__setattr__` and never accepting
       `bool` as a number. `SynestheticConfig` holds each section with a `default_factory`, so no
       section is `None`.
     - Remove `ProjectorConfig.output_dim`, `CompassConfig.metric`, `CompassConfig.mapper` and
       `GroundingConfig.metric`. `TrainingConfig.device` defaults to `"cpu"`.
     - `from_yaml(path)`: read bytes and decode UTF-8; `yaml.compose` with `SafeLoader` to find
       duplicate keys and merge keys (both rejected); `safe_load`; reject an empty or non-mapping
       document, a null section, an unknown section or key; build each section through one
       `_section(cls, mapping, path)` helper. Every failure (`UnicodeDecodeError`,
       `yaml.YAMLError`, a section's `ValueError` or `TypeError`) is raised as
       `ExperimentConfigurationError(f"{path}: {key}: {reason}")`. Each helper stays at xenon
       grade A.
     - `with_overrides(self, overrides: Mapping[str, object]) -> SynestheticConfig`: dotted
       paths; sets exactly the given values, `None` included; an unknown path raises
       `ExperimentConfigurationError`; the sections' own checks apply.
     - `ExperimentConfigurationError` moves here from `configuration.py`.
   - `shared/configuration.py`, `interface/api/main.py`, tests: import the error from its new
     module.
   - `infrastructure/ml/color_mapper_factory.py:38,58`, `interface/cli/generate.py:79`: drop the
     dead `None` guards. Drop the redundant `cast`s at `train.py:111`, `interpretability.py:86`
     and `authorship_scaling_sweep.py:183` (`warn_redundant_casts` fails mypy otherwise).
   - `train.py:167-172`: `_validate_sentiment_source` and `SUPPORTED_SENTIMENT_SOURCES` go; the
     section checks the value.
   - 12 YAMLs: delete `output_dim: 3`. `configs/base.yaml` and `resources/base.yaml` stay
     byte-identical (`test_configuration.py:437-440`).
   - Find and fix code and tests that assign to a section (`grep -rn "config\.[a-z_]*\.[a-z_]*
     ="`) or build one with values the rules reject.
   - `tests/colors_of_meaning/shared/test_synesthetic_config.py`: the fixture's `dataset.name` at
     `:49` and `:77` becomes `imdb`, `:102`'s `DatasetConfig(name="test_dataset")` a real name;
     drop the `output_dim` rows at `:67` and `:264`, `mapper=` at `:105` and `:495`, `metric=` at
     `:107` and `:634`; delete the compass and grounding `metric` and compass `mapper` default
     tests (`:444-450`, `:584-589`); write `1.0e-6` for the smoothing value.
   - New tests in that module: one per malformed-file case (empty, list document, null section,
     unknown section, unknown key, duplicate key, merge key, non-UTF-8, malformed YAML, wrong
     type, `bool` as number, `inf`, `nan`); one passing and one failing case per rule-table row,
     and a passing 0 for each field that may be 0; a section built directly or through
     `dataclasses.replace` is checked; each committed YAML loads to a table of expected values
     (not a re-load of itself); the default device; `with_overrides` (replaces, sets `None`,
     rejects an unknown path, rejects a bad value, leaves the original unchanged); a frozen
     section rejects assignment; a config pickles.

2. [ ] **A guard on `bin/generate`'s commands** (commit 2)
   - `bin/generate`, `run()` (`:228-234`): when `GENERATE_TRACE_FILE` is set, append each
     argument NUL-terminated and then a newline, so every call is recorded argument by argument,
     including under `--dry-run`. `shellcheck -x bin/*` stays clean.
   - New `tests/colors_of_meaning/test_bin_generate_commands.py`:
     - Runs `bin/generate --dry-run --with-book --retrain --documents-dir <tmp corpus>` with
       `GENERATE_TRACE_FILE`, a dummy `ANTHROPIC_API_KEY` (so the book stage is recorded), and a
       `tox` stub on `PATH` (only so `require_tox` passes). `--retrain` records the train calls
       whether or not `artifacts/` exists. A second run adds `--only authorship
       --refresh-scaling --scaling-workers 2`. The temporary corpus is two authors with one
       qualifying book each, so the documents stages run.
     - Keeps the `tox -e <env> -- <flags>` records, checks that their number equals the
       expected count (so an empty recording fails), and parses each with `tyro.cli(<that env's
       Args>, args=flags)`, one parametrised case per call. The env-to-`Args` table is a literal
       table in the test until commit 13 replaces it with the dispatcher's.
   - `pyproject.toml` `[tool.mutmut] also_copy`: add `bin/`.
   - This commit changes no flag, so every recorded call parses at f4f75b1.

3. [ ] **One distance factory** (commit 3)
   - New `infrastructure/ml/distance_calculator_factory.py`; `metric_name()` as above.
   - Replace every construction site:
     - `eval.py:124-137`: the factory; `DistanceChoice`, `DEFAULT_SINKHORN_REG` and
       `_resolved_sinkhorn_reg` go. `eval_suite.py:64`, `authorship.py:50` and
       `compare_objectives.py:73` import `DistanceMetric` and the factory instead of `eval`'s
       private names.
     - `ablate.py:77-86`: the factory; `--metrics` becomes `--distance: List[DistanceMetric]`
       with the same three defaults.
     - `rate_distortion.py:79,156-163`: `RateDistortionDistance` and its factory go;
       `--distance: List[DistanceMetric]`.
     - `compass.py:62-67`, `grounding.py:89-94`, `generate.py:98-103`: the factory; `--metric`
       becomes `--distance: DistanceMetric = "wasserstein"`.
     - `compare.py:31-35`: the factory with `config.distance.metric`.
     - `query.py:54`, `decode_image.py:53`: gain `--config` (default `configs/base.yaml`) and use
       the factory with its metric.
     - `visualize.py:188-192`: the factory with `config.distance.metric`.
     - `train.py:297-302`: the factory with `config.distance.metric` over
       `ColorCodebook.create_uniform_grid(config.codebook.bins_per_dimension)`;
       `--select-on validation` with `--codebook-mode learned` raises before any data loads.
     - `authorship.py:253`, `authorship_scaling_sweep.py:210,251`: the sweep gets the metric and
       `config.distance` (picklable data, not a closure). `json_authorship_scaling_repository`
       reads and writes `distance`; `reports/data/authorship_scaling.json` gains
       `"distance": "jensen_shannon"`; `authorship` refuses, before training, to reuse a manifest
       whose distance differs from the run's unless `--refresh-scaling` is given; the template
       sentence (`authorship.py:520-523`) names the manifest's distance.
   - `bin/generate:452,464`: `--metric exact` → `--distance wasserstein`. README `:400,409,442`,
     `docs/cli.md:164,194,199,480,484,491,504,509,540`: the renames and the four-name
     vocabulary; `docs/cli.md:164` and README `:442` lose the "`sinkhorn_reg: null` makes it
     exact" clause. `README.MD:157` and `docs/cli.md:321` stop saying the sweep always uses
     Jensen-Shannon.
   - Doc guard (`tests/colors_of_meaning/shared/test_docs_claims_consistency.py`): fail on
     `--metric exact` and `--metrics` in README or `docs/`.
   - Tests:
     - The factory: each name gives the right class; `wasserstein` ignores a positive
       `sinkhorn_reg`, checked by the computed distance against an inline `ot.emd2`;
       `sinkhorn` uses the configured value and 1.0 when `None`, checked against an inline
       `ot.sinkhorn2`; `jensen_shannon` and `cosine` take `smoothing_epsilon`; the unknown-name
       message; the entropic calculator's `metric_name()`.
     - The sweep: `pickle.dumps(sweep._train_and_eval)` succeeds; the manifest round-trips its
       distance; a mismatched manifest is refused; a manifest without `distance` is malformed.
     - `train`: the selector receives the configured metric and the uniform grid; the refused
       combination raises before the dataset loads.
     - Each CLI test that patched a calculator class by its CLI path patches
       `create_distance_calculator` at the CLI's import site instead, and checks the metric,
       codebook and config section it receives.
   - The commit-2 test now parses the renamed flags.

4. [ ] **API** (commit 4)
   - `api/main.py`: delete `DISTANCE_METRIC`, `SMOOTHING_EPSILON`, `SINKHORN_REGULARISATION`,
     `FALLBACK_BINS_PER_DIMENSION` and `_select_distance_calculator`; register the factory;
     `_load_query_codebook(artifact_paths, codebook_config)` builds the fallback from
     `bins_per_dimension` and logs `codebook_size_mismatch` (warning, with both sizes) when a
     loaded codebook's `num_bins` differs; `_resolve_runtime_context` (`:109-118`) names its
     error event `experiment_config_invalid` and adds the config path; `_log_query_readiness`
     (`:153-161`) logs `config.distance.metric` and `artifact_paths.codebook_name`;
     `create_health_checker` (`:139`) receives the runtime paths (`codebook_base_path`,
     `codebook_name`, and the directory and file name of `model_path`).
   - README `:525-526`: the variable selects the distance section and the fallback grid.
   - `test_architecture.py`: modules under `interface` import none of
     `WassersteinDistanceCalculator`, `JensenShannonDistanceCalculator`,
     `CosineHistogramDistanceCalculator` (an AST scan of imports, with a planted-violation test
     as spec 047's guards have). It lands here because `api/main.py` imports two of them until
     this commit.
   - Tests: the packaged config gives today's calculator (class and parameters); a
     documents-style config gives Jensen-Shannon; the fallback size follows the config; the
     mismatch warning; the startup error is logged exactly once and re-raised; the readiness log
     carries the configured metric; the health checker gets the runtime paths. The OpenAPI
     snapshot test runs unchanged.

5. [ ] **Dataset registry** (commit 5)
   - New `infrastructure/dataset/dataset_registry.py`.
   - Replace `eval.py:89-121`, `visualize.py:67-75`, `eval_suite.py:176-182`,
     `ablate.py:111-117`, `compare_objectives.py:136-142`, `rate_distortion.py:134-153`,
     `train.py:91-100,175-190`, `interpretability.py:40-46,102-109`,
     `visualize_documents.py:82-96`, `authorship.py:145-153` and
     `authorship_scaling_sweep.py:166-174`. The three `_resolve_paragraphs_per_work` helpers stay
     for now and feed `DocumentCorpusOptions`; commit 6 deletes them.
   - `eval.py:193,209,234,247`: label `--source documents` rows `documents`.
   - `visualize_documents.py:57`: `--figure-split: Literal["train", "validation", "test"]`.
   - `test_architecture.py`: modules under `interface` import no adapter class from
     `infrastructure.dataset` except through `dataset_registry`, with a planted-violation test.
   - Tests: every `DATASET_ADAPTERS` value is a class (`isinstance(v, type)`); with
     `patch.dict(DATASET_ADAPTERS, ...)` of three recording fakes, `create_dataset_repository
     ("imdb")` instantiates only the IMDB one; the unknown-name message; the display names; the
     corpus builder passes all six options; an unknown figure split exits 2. The ~65 tests that
     patch adapter classes by CLI path patch the registry instead.

6. [ ] **Flags over YAML** (commit 6)
   - New `interface/cli/flag_resolution.py`:
     - `ConfigPath(path: str, fill_only: bool = False)`, a frozen dataclass.
     - `FromConfig = Annotated[Optional[T], tyro.conf.DisallowNone,
       tyro.conf.arg(help_behavior_hint="(default: from --config)")]`, and `SampleCap` with the
       same markers over `Union[int, Literal["all"], None]`.
     - `resolve_flags(args, config)`: reads each field's `ConfigPath` through
       `typing.get_type_hints(type(args), include_extras=True)`. Override fields: a given value
       goes to `with_overrides` (`"all"` as `None`); then every such field is filled from the
       effective config (`None` as `"all"` for a `SampleCap`). Fill-only fields: an omitted
       list becomes `[config value]`, a given list stays. Returns `ResolvedRun(config, args)`.
       An override error names the flag (`--max-samples: must be positive`).
   - Mark and resolve the fields in SPEC Decision 2's first seven rows in `eval`, `visualize`,
     `ablate`, `rate_distortion`, `compare_objectives`, `train`, `authorship`,
     `visualize_documents`, `eval_suite`, `compass`, `grounding` and `generate` (`--distance`
     only for the last three; their sections come in commit 7). Each `main` resolves once and
     reads only the resolved objects afterwards; every `_resolve_*` helper, the three
     `_resolve_paragraphs_per_work`, and every `hasattr(config.dataset, ...)` check go.
   - `eval --max-samples`, `rate_distortion --max-samples` (default was 1000) and
     `compare_objectives --train-samples` become `SampleCap`.
   - New `tests/colors_of_meaning/interface/cli/conftest.py`: an `experiment_config` fixture
     returning a real `SynestheticConfig`. Every CLI test that patches `SynestheticConfig` with a
     `Mock` (92) uses it, because the resolver needs real dataclasses.
   - `docs/cli.md:140,143,182,218-220,256,330,338,357`: config-backed defaults read "(the
     configured `dataset.max_samples`)" and so on.
   - Tests: the resolver (omitted takes the YAML; given wins; YAML-omitted takes the schema
     default; `all` gives `None` in the config and `"all"` in the `Args`; a YAML `null` cap gives
     `"all"`; fill-only omitted and given; the error names the flag; bin/generate's exact
     rate-distortion argv resolves); one parametrised test that every `ConfigPath` in every CLI
     names a schema field; for each CLI, one test that an omitted config-backed flag takes the
     YAML value, through `main`; a `FromConfig` flag's help says "(default: from --config)".

7. [ ] **Compass, grounding and generation sections** (commit 7)
   - `compass.py`: `--min-beat-chars`, `--drift-threshold`, `--output-path`, `--figure-path`
     become `FromConfig` with `ConfigPath("compass.*")`.
   - `grounding.py`: `--sample`, `--threshold`, `--output-path` with `grounding.*` paths.
   - `generate.py`: `--model`, `--effort`, `--num-beats`, `--words-per-beat`, `--retry-budget`,
     `--drift-threshold` with `generation.*` paths; `_generation_config` goes, the use case gets
     the resolved `config.generation`; its report and figure paths stay plain flags. Default
     `--config` becomes `configs/structured.yaml`.
   - `configs/structured.yaml`: add `compass: {drift_threshold: 48.2, min_beat_chars: 200}`;
     task 1's expected-values table changes for `structured.yaml`.
   - `bin/generate:446-454`: drop `--drift-threshold 48.2` and `--min-beat-chars 200`.
     `docs/cli.md:480-492` says the calibration lives in `configs/structured.yaml`;
     `docs/cli.md:538` says compass's configured 48.2 does not carry over to `generate`.
   - Tests: per CLI, each section field reaches the use case when the flag is omitted (one test
     per field, through `main`); a flag beats the section; generate's figure path does not come
     from `compass.figure_path`.

8. [ ] **Configured splits and mini-batch** (commit 8)
   - The four use cases take `train_split` and `test_split`; `eval`, `eval_suite`, `ablate`,
     `rate_distortion`, `compare_objectives`, `authorship` and `visualize` pass
     `config.dataset.train_split` and `test_split`; the scaling sweep receives them.
   - The three mappers' mini-batch from `config.training.batch_size`.
   - Tests: each use case draws the splits it is given (a fake repository records the split
     names); the CLIs pass the configured names; the sweep's evaluation draws them; a configured
     batch size of 8 gives 8-row batches in each mapper.

9. [ ] **Projectors, codebooks and inputs** (commit 9)
   - `load_color_mapper` in `color_mapper_factory.py`.
   - `encode.py:35-43`, `compress.py:35-43`, `encode_image.py:48-57`, `visualize.py:85-91,
     179-185`, `visualize_corpus.py:57-68`: `--mapper-type: MapperType = "unconstrained"` and
     `load_color_mapper`. `compare_objectives.py:211-221` and `interpretability` keep their
     construction (SPEC Decision 6).
   - `eval.py:78`, `eval_suite.py:171`, `ablate.py:72`, `rate_distortion.py:124`, `train.py:71`,
     `authorship.py:126`, `visualize_documents.py:50`: `mapper_type: MapperType`.
   - `compass.py:45`, `grounding.py:71`, `generate.py:55`: `--mapper structured|plain` →
     `--mapper-type: MapperType` (defaults `structured`, `unconstrained`, `structured`);
     `_MAPPER_TYPES` goes. `bin/generate:451`: `--mapper-type structured`; `:385` (eval-suite),
     `:412-422` (rate-distortion) and `:463` (grounding): `--mapper-type supervised`.
   - `eval.py:75`, `eval_suite.py:170`, `compare_objectives.py:122`: `--codebook-path` →
     `--codebook-name`. `bin/generate:437`. `compare.py:20,34`: `--codebook-name` (default
     `DEFAULT_CODEBOOK_NAME`) replaces the hard-coded name.
   - Artifact defaults: every CLI default of `artifacts/models/projector.pth`, `codebook_4096`
     and `artifacts/encoded/test_documents.pkl` uses the `shared/configuration.py` constants
     (`DEFAULT_MODEL_PATH`, `DEFAULT_CODEBOOK_NAME` and friends).
   - `codebook_loading.py`: `load_text_lines(path)` (UTF-8, stripped non-blank lines) replaces
     `train.py:138-140`, `encode.py:30-32` and `encode_image.py:37-39`;
     `load_encoded_documents(path)` replaces `compare.py:41-43`, `query.py:44-46` and
     `decode_image.py:33-38` (an empty path still means "no corpus" for `decode_image`).
   - `train.py:68` default `data/sample_train.txt`; `encode.py:24` default
     `data/sample_test.txt`; `compress.py:29`: `embeddings_path` has no default.
     `pyproject.toml` `also_copy`: add `data/`.
   - `visualize.py:109`, `train.py:319`: read codebooks through `load_codebook`; `train` keeps
     the repository for saving.
   - README `:180,400`, `docs/cli.md:42,77-79,89,103-106,114-120,147,185,212,263,357-358,375,
     422-426,480-540`: the new and renamed flags, and what `compress` reads. Doc guard: `--mapper
     ` (the old flag, with its trailing space) and `--codebook-path`.
   - Tests: each of the five CLIs loads a structured checkpoint through `load_color_mapper`
     (patched at the import site, checking the type and path); in one process, `encode`'s output
     with a tiny projector's state dict saved to `tmp_path` and a stubbed embedder equals an
     inline `PyTorchColorMapper` + `load_weights` + `QuantizedColorMapper` +
     `EncodeDocumentUseCase` reference; an unknown mapper type exits 2 in each of the seven
     retyped CLIs; `compare` uses the named codebook; the two readers; the tracked default paths
     exist (`Path(...).is_file()`); `compress` without `--embeddings-path` exits 2.

10. [ ] **visualize, sweeps, bits per token, train's checks** (commit 10)
    - `visualize.py:120,138,158,159`: `seed=config.training.seed`; `:98-101` skips documents with
      no sentences; `--max-samples` → `--figure-samples` (`docs/cli.md:350-357`).
    - `eval_suite.py:162-163`: `--datasets: List[DatasetName]`, `--methods: List[<the method
      Literal>]`; load the mapper and codebook only when a colour method (`color`,
      `document_color`, `document_code`) is among the methods.
    - `eval.py:157,164`: `math.log2(codebook.num_bins)`.
    - `ablate.py`: `--codebooks` takes specs; `DEFAULT_CODEBOOKS = ["grid1000=grid:10",
      "learned1000=learned:1000", "grid4096=grid:16", "learned4096=learned:4096"]`; specs are
      parsed, labels checked for duplicates and artifact names checked (without
      `FileColorCodebookRepository`'s `mkdir`) before any embedding; learned palettes are fitted
      with the existing k-means factory on the sentence embeddings of the training draw
      (`train_split`, `max_samples`, `seed`), encoded once in a batch, logging a warning when the
      size exceeds the distinct colours; the table and JSON gain `bits_per_token`
      (`log2(num_bins)`) and `distinct_colours`; `COLOR_HISTOGRAM_BITS_PER_TOKEN` goes.
      `docs/cli.md:194-199` and `docs/design.md:244-245`, with the default run's cost.
    - `train.py:72`: `--codebook-mode: Literal["uniform", "learned"]` (the use case's modes,
      `train_color_mapping_use_case.py:20,95-97`). `train --source documents` refuses
      `structured_mapper.sentiment_source: labels` before any data loads (`train.py:192-200`).
    - `rate_distortion.py:81-83`: `NO_INVERSION_SUMMARY` becomes "No distance inverts: accuracy
      is highest at the widest budget under every distance."
    - Tests: the seeded draws (checking the `seed` passed); a sentence-less document is skipped;
      a bad dataset or method exits 2 before any load; a tfidf-only `eval_suite` loads no
      mapper; bits per token for a 1,000- and a 4,096-colour codebook; each spec form; a bad
      spec, a duplicate label, a grid below 2 and an unknown artifact fail before embedding; the
      default set needs no artifact (built in a temp directory with no `artifacts/`, the
      embedder patched); the palette-size warning; the sentiment refusal; the summary text.

11. [ ] **Reproduce renderer** (commit 11)
    - New `interface/cli/reproduce_command.py`: for each field of the resolved `Args` in
      declaration order, except `execution_only`, emit the flag tyro accepts (`--name value`,
      lists as repeated values, `--flag`/`--no-flag` for booleans, `--name=value` for a scalar
      starting with `-`), every token through `shlex.quote`.
    - Replace `eval_suite.py:452-464`, `rate_distortion.py:496-520`,
      `compare_objectives.py:440-454`, `authorship.py:311-325`, `interpretability.py:219-225`,
      `compass.py:112-118`, `grounding.py:138-143`. `authorship`'s figure line renders
      `resolve_flags(VisualizeDocumentsArgs(config=..., model_path=..., codebook_name=...,
      mapper_type=..., documents_dir=...), SynestheticConfig.from_yaml(args.config))`, against a
      freshly loaded config, so it shows `--paragraphs-per-work 300`. `authorship` declares
      `scaling_workers` and `refresh_scaling` execution-only.
    - `test_architecture.py`: CLI `Args` use no `tyro.conf.arg(name=...)`, no aliases and no
      nested dataclasses, which the renderer does not handle.
    - Tests: a Hypothesis round-trip per command (23, parametrised), with an example count that
      keeps the suite within its 60 s budget: build `Args` from the command's field strategies
      (list items that do not start with `-`), render, parse with `tyro.cli`, compare. Plus the
      quoting of a value with a space, a negative scalar, and the authorship figure line's cap.
      The existing reproduce-string tests (`test_eval_suite.py:404` and the rest) are rewritten
      against the new format.

12. [ ] **Logging** (commit 12)
    - `json_logging.configure_logging(level, attach_main_logger=False)`: attaches the same
      handler and level to `logging.getLogger("__main__")`, once.
    - `entry_point.run_cli`: `configure_logging(attach_main_logger=main.__module__ ==
      "__main__")`; bind the correlation id; parse; log `cli_started` with `command` (the last
      component of `sys.modules[main.__module__].__spec__.name`, or of the module name when
      there is no spec) and `arguments` (the parsed dataclass as a mapping, paths as strings);
      call `main`.
    - `docs/design.md:62-64`: the handler is attached to the package logger, and to `__main__`
      when a CLI runs as a script.
    - Tests (module-level functions as `main`, and a fixture that restores the `__main__`
      logger's handlers): a `__main__` module's INFO event reaches the JSON output once; a
      package module's event is written once (no second handler); `cli_started` carries the real
      command name under a `__main__` module with a `__spec__`, the arguments and the bound
      correlation id; calling `configure_logging` twice attaches one handler.

13. [ ] **Dispatcher** (commit 13)
    - `entry_point.run_cli(main, args_type, args=None, prog=None)`: passes both to `tyro.cli`.
    - `cli/main.py`: `COMMAND_LOADERS: Mapping[str, Callable[[], ModuleType]]` with one literal
      `importlib.import_module("colors_of_meaning.interface.cli.<name>")` per command;
      `run(argv=None)`: `argparse` with a `command` positional, `choices=sorted(COMMAND_LOADERS)`
      and no `metavar` (so the usage line lists the commands), applied to `argv[:1]` only; the
      chosen module's `main` and its single parameter's type from `typing.get_type_hints`;
      `run_cli(main, args_type, args=argv[1:], prog=f"colors-of-meaning-cli {command}")`. No
      `__main__` guard.
    - `pyproject.toml`: remove `click` from `[project].dependencies`; `uv lock` with uv 0.14.
      `tox.ini`'s `cli` env is unchanged.
    - `test_architecture.py`: the table's keys equal the stems of the modules started through
      `run_cli`; each loader returns the module of its name.
    - `tests/.../test_main.py` rewritten: no command exits 2; `--help` exits 0 and lists every
      command; an unknown command exits 2; `eval --help` exits 0 and prints eval's own help under
      `colors-of-meaning-cli eval`; a command calls `run_cli` with that module's `main`, `Args`,
      the remaining arguments and the `prog`; per command (parametrised), the resolved `Args`
      type is the one its `__main__` guard passes (read from the guard's AST); a subprocess
      check that top-level help leaves `torch` and `numpy` out of `sys.modules`; `run_cli` uses
      the given `args`, not `sys.argv`.
    - The commit-2 test reads `COMMAND_LOADERS` instead of its own table.
    - `docs/cli.md:556`, README Development: the dispatcher.

14. [ ] **Documents projector, documents training cap, regeneration** (commit 14)
    - `bin/generate:484-499`: add `--model-path "${DOCUMENTS_MODEL}" --mapper-type supervised`;
      `:360-368`: drop `--paragraphs-per-work`.
    - `rate_distortion.py` report template line 7: "k-NN classification accuracy".
    - README `:173-176`: cite only the AG News report for the inversion diagnosis. README `:434`
      and `docs/cli.md:211-234`: the documents example is `bin/generate`'s documents stage
      command, which writes `reports/documents_rate_distortion.md`; the flag list gains
      `--config`, `--model-path` and `--mapper-type`.
    - Regenerate, in a worktree of this commit with real copies of `artifacts/` and `documents/`
      (not symlinks: `bin/generate`'s `find` skips them), with the CI toolchain:
      `./bin/generate --only eval-suite --only interpretability --only rate-distortion
      --only structure-objective --only compass --only grounding --only documents-rate-distortion
      --only authorship`.
    - Compare with the committed reports. Every difference must be one SPEC Decision 11 lists;
      anything else is investigated before committing. Commit the regenerated files.

15. [ ] **Docs** (commit 15)
    - `docs/cli.md`: a "Config and flags" section (the rule, the help text, `all`, which flags
      are config-backed and which are not), the distance vocabulary in one place, the
      dispatcher; corrections at `:53-56` (five CLIs take the corpus-source flags) and `:153-154`
      (`eval --task retrieval` raises for TF-IDF; only `eval_suite` skips it).
    - README Development and CLI sections: the same, briefly.
    - `docs/design.md`: the shared factories and the config rule.
    - `.specs/ROADMAP.md`: the spec 048 entry.
    - `.claude/CLAUDE.md` (if approved): the `cli/` tree and `:255` list, the `ml/` and
      `dataset/` lines (`:230-231`) and the infrastructure tree, the `synesthetic_config.py`
      description.
    - SPEC "Verification of the implementation".

## Acceptance Criteria Coverage

| SPEC section | Tasks |
|---|---|
| Config | 1, 7 (structured.yaml), 8 (batch size) |
| Flags over YAML | 6, 7, 8, 10 (`--figure-samples`) |
| Distances | 3, 4 |
| Datasets and corpora | 5 |
| Mappers, codebooks and inputs | 9 |
| Reproduce lines | 11 |
| Other fixes | 3 (train), 4, 10, 12 |
| Console script | 13 |
| `bin/generate`, reports and docs | 2, 3, 7, 9, 14, 15 |
| Gate | every commit |

## Testing Strategy

- Spec 047's rules hold: `test_should_` names, at most two checks per test, no assertions
  outside test functions, more than bare mock-call checks, seeded randomness, no network.
- Prefer observable results over mock calls: computed distances against inline POT references,
  real `SynestheticConfig` objects, real codebooks built with `create_uniform_grid`, files written
  to `tmp_path`.
- Where a CLI test must patch, it patches the shared factory or registry at the CLI's import
  site and checks the arguments it receives.
- Each new architecture guard gets a planted-violation test.
- Iterate with the fast venv; finish each commit with the full `tox` in a clean worktree, using
  uv 0.14.0, tox 4.71.1 and tox-uv 1.40.1 as CI does, plus `shellcheck -x bin/*` for commits 2,
  3, 7, 9 and 14.
- Measure the suite's wall time at f4f75b1 and at each commit; the total growth stays within
  60 s.
- After commit 13, run CI's `./bin/test` in the local builder image (arm64).

## Observability Plan

- `cli_started` from `run_cli`, and the CLI modules' own INFO events written once.
- `experiment_config_invalid` (renamed, with the path), `codebook_size_mismatch`, and the
  readiness log's real values, from the API.
- `ablate` logs a warning when a learned palette is larger than the distinct training colours.

## Risks and Mitigations

- **Test churn.** About 150 tests move their dataset or distance patch targets, up to 257 patch
  something in a CLI namespace, and 92 replace `Mock` configs. → One shared real-config fixture,
  and the churn spread over the commit that causes it.
- **Self-validating sections reject values tests or code use.** → Task 1 greps for direct
  construction, runs the full suite at commit 1, and allows 0 wherever the rule table does.
- **A default moves a `bin/generate` stage's value.** → The SPEC's trace, the commit-2 test
  that parses every recorded call, the resolver test on bin/generate's rate-distortion argv, and
  the regeneration diff in commit 14, where any unpredicted difference stops the commit.
- **A closure or lambda breaks the sweep's process pool.** → The sweep holds plain data, and a
  test pickles it; the existing sweep tests use a thread pool and would not catch it.
- **Regeneration time and disk.** Eight stages take about 3 h 30 min, and the tox envs about
  5 GB. → Run once, on commit 14's tree; delete the regeneration worktree afterwards.
- **`semgrep` blocks dynamic imports.** → Literal imports in the dispatcher table (measured in
  the trial).
- **xenon grade A for the loader, the sections' checks and the spec parser.** → Small helpers,
  checked per commit.
- **Hypothesis run time.** → A per-command example count chosen against the 60 s budget.
- **The amd64 CI runner differs from the local arm64 runs.** → The PR gate runs amd64, as for
  spec 047.
