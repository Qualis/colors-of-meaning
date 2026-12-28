# Feature: One dataset registry, one distance factory, an authoritative config

## Overview

Review fix #7 asked to "merge the duplicated CLI helpers into one dataset registry and one distance
factory; make the config file authoritative". The review's evidence (finding 13) was that
`train` could not load 20 Newsgroups, that two default data paths do not exist, that the
`generate` config was mostly ignored and its `compass:` and `grounding:` sections read by nothing,
that the `colors-of-meaning-cli` console script printed "coconuts", and that about six copies of
the dataset setup and five of the distance factory were scattered across the CLIs.

The investigation for this spec re-read all 27 modules under `interface/cli/` on `main` (f4f75b1),
the config schema, every YAML, `bin/generate`, `tox.ini`, the API composition and the CLI tests.
Each claim was checked a second time (58 confirmed, 9 confirmed with corrections, none refuted):

- **One item is fixed.** `train` loads 20 Newsgroups since f9694e6 (`train.py:95` reads
  `newsgroups`).
- **The duplication is larger than the review counted.**
  - Dataset setup: 8 copies (`eval.py:89`, `visualize.py:67`, `eval_suite.py:176`,
    `ablate.py:111`, `compare_objectives.py:136`, `rate_distortion.py:134`, `train.py:91`,
    `interpretability.py:40`), with three error behaviours (a bare `KeyError`, a `ValueError` that
    lists the supported names, an import-time dict). Only `train` reads `config.dataset.name`.
  - Document corpus: 6 builders and 3 identical `paragraphs_per_work` resolvers. Two of them
    ignore `configs/documents.yaml`'s cap of 300 and use a flag default of 60.
  - Distances: 7 functions named `_create_distance_calculator`, 6 inline constructions in 5
    modules, and the API's own selector. They use five vocabularies (`{wasserstein, sinkhorn,
    jensen_shannon}`, `{wasserstein, jensen_shannon, cosine}`, `{wasserstein, jensen_shannon}`,
    `{exact, jensen_shannon}` and none) and two error texts. `eval_suite`, `authorship` and
    `compare_objectives` import `eval`'s private factory across CLI modules.
  - Mappers: 6 CLIs build `PyTorchColorMapper` by hand, so 5 of them (`encode`, `compress`,
    `encode_image`, `visualize`, `visualize_corpus`) cannot load a structured projector: loading
    `structured_projector.pth` raises `RuntimeError`. `compass`, `grounding` and `generate` each
    copy a `--mapper structured|plain` vocabulary that maps onto the factory's names, and seven
    other CLIs take `--mapper-type` as a free string.
  - Reproduce lines: 8 hand-written builders. Several omit flags that change results
    (`rate_distortion` drops `--model-path`, `--mapper-type` and `--k-neighbors`;
    `compare_objectives` drops `--train-samples` and `--downstream-arms`; `authorship` drops five).
    None shell-quotes.
- **The config is not authoritative.**
  - `run_cli` hands `tyro` dataclasses whose defaults are filled in, so a CLI cannot tell an
    explicit flag from a default, and a hard default always beats the YAML. Five CLIs (`eval`,
    `train`, `visualize_documents`, `compare_objectives`, `rate_distortion`) work around this for
    some flags with `None` defaults; the rest do not.
  - `config.compass` and `config.grounding` are parsed and read by no module. `generate`
    overwrites 6 of the 8 `generation` fields with its flag defaults (`generate.py:78-89`).
  - `config.distance.metric` is read by one CLI, `compare`, which maps every value other than
    `wasserstein` to Jensen-Shannon without an error. The other CLIs take the metric from a flag
    or hard-code it (`query`, `decode_image`, `visualize`, `train`'s validation selector). The
    API loads its experiment config (`APP_EXPERIMENT_CONFIG`) but builds its distance from module
    constants, so the README's claim that the variable selects the configuration is false for the
    distance (`README.MD:525-526`).
  - A positive `distance.sinkhorn_reg` silently turns every `wasserstein` and `exact` into an
    entropic Sinkhorn distance, while the reports print "exact Earth-Mover" and the calculator
    still names itself `wasserstein`.
  - The loader drops unknown top-level sections, keeps the last of two duplicate keys, loads a
    metric typo, reads `1e-6` as a string, and fails on an empty file with a bare
    `AttributeError`. `projector.output_dim` is set in all 12 YAMLs and read nowhere.
    `training.device` defaults to `cuda` while every YAML says `cpu`. `training.batch_size` never
    sets the projector's training mini-batch: all three mappers hard-code `min(32, n)`.
- **More bugs.**
  - The documents rate-distortion report was computed with the AG News projector, because
    `bin/generate:484-499` passes no `--model-path`. README.MD:434 and `docs/cli.md:214` document
    the same command.
  - `bin/generate:366` retrains the documents projector at 60 paragraphs per work, while the
    committed projector and `configs/documents.yaml` use 300.
  - `visualize` samples with no seed (`visualize.py:120,138,158`), and raises on a document with
    no sentences where `visualize_documents` and `visualize_corpus` skip it.
  - `ablate`'s default codebooks (`codebook_1024`, `codebook_learned`) are produced by nothing,
    and 1,024 is not a cube, so the default run fails.
  - `compare` ranks with a hard-coded `codebook_4096`, whatever `encode` used.
  - `compress` defaults to `artifacts/encoded/test_embeddings.npy`, which nothing in the repo
    writes, so its documented command fails.
  - `eval` reports 12 bits per token whatever the codebook, and labels `--source documents` runs
    `ag_news`.
  - `eval_suite` validates `--datasets` and `--methods` only after loading the projector.
  - `train`'s validation selector always uses Jensen-Shannon on a uniform grid, whatever the
    config's metric; `--codebook-mode` accepts any string. With `--source documents` it accepts
    `structured_mapper.sentiment_source: labels` and then trains with no sentiment target.
  - The authorship scaling sweep always uses Jensen-Shannon, whatever `--distance` says, and its
    manifest does not record the distance it was computed with.
  - `rate_distortion` prints "so the earlier inversion was a metric artifact" whenever no
    distance inverts, a claim about an earlier run that the current run cannot support.
  - `visualize_documents --figure-split` accepts any string; an unknown split draws nothing and
    the run fails with "No paragraphs were encoded".
  - Under `python -m`, a CLI's module logger is `__main__`, and `configure_logging` attaches its
    handler only to `colors_of_meaning`, so the 12 CLIs that log through a module logger lose
    their INFO events.
  - The API's readiness log reports the module constants for the codebook and metric, not the
    values it serves with, and its health checker ignores the runtime artifact paths (latent:
    the paths are always the defaults today).
  - `train` and `encode` default to `data/train.txt` and `data/test.txt`, which do not exist.
  - `colors-of-meaning-cli` is a click stub that prints "coconuts".
  - `docs/cli.md:53-56` says the corpus-source flags belong to two CLIs (five take them), and
    `:153-154` says `eval --task retrieval` skips TF-IDF (it raises; only `eval_suite` skips it).

On 2026-12-25 the owner chose:

1. **Flags override, the YAML fills** (Decision 1). For every value that is both a CLI flag and a
   config field, an explicit flag wins, otherwise the YAML value, otherwise the schema default.
   The unread `compass`, `grounding` and `generation` sections are wired in.
2. **One distance vocabulary, with `exact` renamed** (Decision 3). Every CLI accepts
   `wasserstein` (always exact Earth-Mover), `sinkhorn` (the only entropic one),
   `jensen_shannon` and `cosine`. `exact` becomes `wasserstein`, and the affected reports are
   regenerated.
3. **Fix every bug found, and regenerate** (Decision 10). This includes the documents
   rate-distortion report, whose colour-VQ rows change.
4. **A real console script** (Decision 9). `colors-of-meaning-cli <command> [flags]` runs any of
   the 23 CLIs through the same logging and correlation id.

Six trials then checked the design in private copies of `main`:

- A dispatcher prototype found every command's `Args` type and kept top-level help under 0.1 s
  without importing torch.
- A reproduce-line renderer round-tripped through `tyro` for all 23 `Args` types, every
  `bin/generate` call and 34,500 generated instances.
- `tyro` 1.0.17 can mark a flag as "not given" without a visible sentinel (`Optional` with
  `DisallowNone`), and carries a config path as annotation metadata.
- A strict loader read every committed YAML to the same values and types.
- The documents rate-distortion run was reproduced byte for byte, then re-run with the documents
  projector to measure exactly which rows move.
- `ablate` with codebooks built from specs ran end to end with no codebook artifacts.
- The API on the shared factory kept the same calculator and the same OpenAPI snapshot.
- A stage-by-stage trace found that no number in any committed report changes except the
  documents rate-distortion rows (Decision 11).

An adversarial review of the first draft of this spec and its plan (108 findings: 92 confirmed,
16 confirmed with corrections) is folded into both.

## User Stories

- As a researcher, I want one place that turns a dataset name into a repository and one that
  turns a distance name into a calculator, so that every CLI accepts the same names, raises the
  same errors and computes the same thing.
- As a researcher, I want the YAML I pass with `--config` to decide every value it names unless
  I override it on the command line, so that a config file describes the run.
- As a researcher, I want `wasserstein` to mean exact Earth-Mover everywhere, so that a report
  that says "exact" is exact.
- As a reader of a committed report, I want its reproduce line to list every flag the run used,
  so that pasting it at the report's commit, with the YAML committed alongside, re-runs the same
  experiment.
- As an evaluator of the repository, I want `colors-of-meaning-cli` to run the real commands and
  the documents rate-distortion report to measure the documents projector, so that what the
  repository ships is what it says.
- As a maintainer, I want an architecture test that fails when a CLI builds its own distance
  calculator or dataset adapter, so that the duplication cannot grow back.

## Acceptance Criteria

### Config

- [ ] Given a YAML that is empty, is not a mapping, has a null section, an unknown section, an
  unknown key, a duplicate key, a merge key, a value of the wrong type (a boolean where a number
  is expected included) or a non-finite number, when it is loaded, then
  `ExperimentConfigurationError` is raised naming the file and the offending key, and a
  non-UTF-8 file or malformed YAML raises the same error.
- [ ] Given a field outside the rules in Decision 4 (a `distance.metric` outside `wasserstein |
  sinkhorn | jensen_shannon | cosine`, a `dataset.name` outside `ag_news | imdb | newsgroups`, a
  `sinkhorn_reg` that is not `null` or positive and finite, a negative seed, a grid below 2 bins
  per axis, and so on), when a section is built, then it fails with that error, whether it was
  built by the loader, by an override, by `dataclasses.replace` or directly. Each field that may
  be 0 accepts 0.
- [ ] Given every committed YAML (`configs/*.yaml`, `src/colors_of_meaning/resources/base.yaml`),
  when it is loaded strictly, then it loads to the same values and types as on `main`, apart from
  the fields this spec removes and the `compass` section it adds to `configs/structured.yaml`.
- [ ] `projector.output_dim`, `compass.metric`, `compass.mapper` and `grounding.metric` are
  removed from the schema and from every YAML. The two `base.yaml` copies stay byte-identical.
- [ ] `training.device` defaults to `cpu`, and `training.batch_size` sets the projector's
  training mini-batch in all three mappers (`min(batch_size, n)`).
- [ ] Given a config and a mapping from dotted paths to values, when `with_overrides` applies
  it, then a new config is returned in which each given value, `None` included, replaces its
  field; the original is unchanged; an unknown path raises.

### Flags over YAML

- [ ] Given a CLI flag that sets the same single value as a config field (the table in Decision
  2), when the flag is omitted, then the YAML value applies; when it is given, it wins; when the
  YAML omits the field, the schema default applies. The flag declares its config path in its own
  annotation, and its help text reads "(default: from --config)". A test fails when a declared
  path does not exist in the schema.
- [ ] Given `rate_distortion --distance` or `--seeds` (lists filled from a single config field),
  when the flag is omitted, then it becomes a one-element list of the config value; when it is
  given, the list is used as given and the config is not changed.
- [ ] Given `--max-samples` on `eval` or `rate_distortion`, or `--train-samples` on
  `compare_objectives`, when the value `all` is given, then the whole split is used, whatever the
  YAML says. `None` is not accepted on the command line. When the effective cap is "no cap",
  whether from `all` or from a YAML `null`, the resolved arguments hold `all`.
- [ ] Given `compass`, `grounding` or `generate`, when their flags are omitted, then the values
  come from the `compass`, `grounding` and `generation` sections. `generate` reads
  `generation.model`, `effort`, `num_beats`, `words_per_beat`, `retry_budget` and
  `drift_threshold`; its report and figure paths never resolve through `compass`.
- [ ] `configs/structured.yaml` carries the compass calibration (`compass.drift_threshold: 48.2`,
  `min_beat_chars: 200`), so `bin/generate`'s compass stage needs no threshold flag.
- [ ] `EvaluateUseCase`, `RetrievalEvaluateUseCase`, `ChanceFloorUseCase`,
  `AblationSweepUseCase` and the authorship scaling sweep draw from `config.dataset.train_split`
  and `test_split` instead of literal `"train"` and `"test"`.
- [ ] Flags that cap a different draw from `dataset.max_samples` keep their own meaning and are
  not config-backed: `interpretability --max-samples` (the test split), `visualize
  --figure-samples` (renamed from `--max-samples`, the figure draws),
  `visualize_documents --max-figure-samples`, `eval_suite --budget(s)` and
  `compare_objectives --budget`. Sweep axes that list several values (`eval_suite --datasets`,
  `--methods`, `interpretability --topic-datasets`, `ablate --codebooks`, `ablate --distance`,
  `compare_objectives --seeds` and `--downstream-seeds`) keep their own defaults.

### Distances

- [ ] One factory, `create_distance_calculator(metric, codebook, distance_config)`, builds every
  colour-histogram distance in `src`. `wasserstein` is exact Earth-Mover whatever
  `sinkhorn_reg` says; `sinkhorn` uses `distance_config.sinkhorn_reg`, or 1.0 when it is `null`;
  `jensen_shannon` and `cosine` use `smoothing_epsilon`. An unknown name raises
  `ValueError("Unknown distance: X. Supported: wasserstein, sinkhorn, jensen_shannon, cosine")`.
  The entropic calculator's `metric_name()` is `sinkhorn`.
- [ ] The vocabulary is one `Literal`, `DistanceMetric`, in `shared/synesthetic_config.py`. Every
  CLI that takes a distance names the flag `--distance` and accepts the whole vocabulary. This
  renames `compass`, `grounding` and `generate`'s `--metric` and `ablate`'s `--metrics`.
- [ ] `compare`, `query`, `decode_image` and `visualize` have no distance flag: they read
  `distance.metric` through the factory. `compare` rejects an unknown metric (through the
  loader) instead of falling back to Jensen-Shannon.
- [ ] `train`'s validation selector uses `distance.metric` through the factory over the uniform
  grid of `codebook.bins_per_dimension`. `--select-on validation` together with
  `--codebook-mode learned` is refused before any data loads, because the learned palette is
  fitted only after the checkpoint is chosen.
- [ ] The authorship scaling sweep uses the run's distance. Its manifest records the distance it
  was computed with (the committed one gains `"distance": "jensen_shannon"`); a run whose
  distance differs from the manifest's, without `--refresh-scaling`, is refused with an error
  naming both. The report sentence names the manifest's distance. The sweep holds the metric and
  the frozen `DistanceConfig`, not a closure, so its process pool can pickle it.
- [ ] An architecture test fails when a module under `interface/` imports a concrete
  `DistanceCalculator` class.

### Datasets and corpora

- [ ] One registry, `create_dataset_repository(name)`, maps `ag_news | imdb | newsgroups` to
  their adapter classes, instantiates only the one asked for (`NewsgroupsDatasetAdapter` fetches
  in its constructor), and raises `ValueError("Unknown dataset: X. Supported: ag_news, imdb,
  newsgroups")`. It also holds the display names `interpretability` uses today.
- [ ] One builder makes the document corpus from its six options. It replaces the 6 builders,
  and the config rule replaces the 3 resolvers.
- [ ] An architecture test fails when a module under `interface/` imports a dataset adapter
  class.
- [ ] `eval --source documents` labels its rows `documents`, not the unused `--dataset`.
- [ ] `visualize_documents --figure-split` accepts only `train`, `validation` or `test`.

### Mappers, codebooks and inputs

- [ ] Every CLI that loads a projector takes `--mapper-type unconstrained | structured |
  supervised` (the `MapperType` vocabulary) and builds it through `load_color_mapper`, except
  `compare_objectives` (each arm sets options the factory does not express) and
  `interpretability` (its report reads the structured mapper's heads, so the type is fixed).
  `compass`, `grounding` and `generate`'s `--mapper structured | plain` becomes `--mapper-type`
  (defaults `structured`, `unconstrained`, `structured`); the seven free-string `--mapper-type`
  fields become `MapperType`.
- [ ] Given `encode` with `structured_projector.pth --mapper-type structured`, when it runs,
  then it encodes. Given an unconstrained projector, its output equals that of a
  `PyTorchColorMapper` built directly, as on `main`, computed in the same test.
- [ ] Every CLI that loads a codebook takes `--codebook-name`; `eval`, `eval_suite` and
  `compare_objectives`'s `--codebook-path` is renamed. `compare` takes `--codebook-name` instead
  of hard-coding `codebook_4096`.
- [ ] Artifact defaults come from the `DEFAULT_*` constants in `shared/configuration.py`, not
  repeated literals.
- [ ] `train --dataset-path` defaults to `data/sample_train.txt` and `encode --dataset-path` to
  `data/sample_test.txt`, which are tracked. One helper reads line-delimited text files, and one
  reads encoded-document pickles.
- [ ] `compress --embeddings-path` is required, and `docs/cli.md` says what it reads.

### Reproduce lines

- [ ] One renderer writes every committed report's reproduce line: `tox -e <env> -- <flags>`
  listing every `Args` field at the value the run used (config-backed fields at their resolved
  values), shell-quoted, except fields declared execution-only (`authorship --scaling-workers`,
  `--refresh-scaling`).
- [ ] A property test per command checks that parsing a rendered line gives back the resolved
  `Args`.
- [ ] `authorship`'s report line for the `visualize_documents` figures is rendered from
  `VisualizeDocumentsArgs` resolved against the YAML as loaded, not against `authorship`'s own
  overrides, so it shows the figures' cap of 300, not the evaluation's 60.

### Other fixes

- [ ] `visualize` draws with `config.training.seed` and skips documents with no sentences, as
  its siblings do.
- [ ] `ablate --codebooks` takes `label=grid:<bins>`, `label=learned:<size>` or
  `label=<artifact name>`. The default is the matched-rate set `grid1000=grid:10
  learned1000=learned:1000 grid4096=grid:16 learned4096=learned:4096`, which runs on a checkout
  with no codebook artifacts. A bad spec, a duplicate label, a grid below 2 bins per axis or an
  unknown artifact fails before any embedding is computed. A learned palette is fitted on the
  sentence embeddings of the training draw the evaluation uses; when it is larger than the
  number of distinct training colours, a warning is logged after fitting. The table and JSON
  report `bits_per_token` (`log2(num_bins)`) and `distinct_colours`.
- [ ] `eval` reports `log2(codebook.num_bins)` bits per token.
- [ ] `eval_suite` rejects an unknown dataset, method or distance at parse time and loads the
  projector and codebook only when a colour method runs.
- [ ] `train --codebook-mode` is `Literal["uniform", "learned"]`. `train --source documents`
  refuses `structured_mapper.sentiment_source: labels`, because author labels are not sentiment.
- [ ] `rate_distortion`'s summary when no distance inverts states only what the run shows.
- [ ] The API builds its distance through the factory from the experiment config and its
  fallback grid from `config.codebook.bins_per_dimension`. A loaded codebook whose size differs
  from the config logs `codebook_size_mismatch`. The existing startup error log becomes
  `experiment_config_invalid`, with the config path, and is written once. The readiness log
  reports the configured metric and the served codebook's name, and the health checker is built
  from the runtime artifact paths. With the packaged config, the calculator and the OpenAPI
  snapshot are unchanged.
- [ ] `run_cli` logs one `cli_started` event with the command's name and its arguments. When the
  command runs as `__main__`, it also attaches the JSON handler to the `__main__` logger, so each
  event a CLI logs is written exactly once under `python -m`, `tox`, `bin/generate` and the
  dispatcher.

### Console script

- [ ] `colors-of-meaning-cli <command> [flags]` runs the CLI named `<command>` (the module stem,
  which is also its tox env name) through `run_cli`, with `prog` set so its help and errors name
  the dispatcher. `colors-of-meaning-cli <command> --help` prints that command's help. No
  command, or an unknown one, exits 2 with a usage line that lists the commands; `--help` exits
  0. Top-level help imports neither torch nor numpy.
- [ ] An architecture test fails when the dispatcher's command table and the modules started
  through `run_cli` differ.
- [ ] `click` leaves `[project].dependencies`; `tox -e cli`, unchanged, runs the dispatcher.

### `bin/generate`, reports and docs

- [ ] `bin/generate` passes the renamed flags. Its documents rate-distortion stage passes the
  documents projector (`--model-path "${DOCUMENTS_MODEL}" --mapper-type supervised`); every stage
  that loads `projector.pth` (eval-suite, rate-distortion, grounding) passes `--mapper-type
  supervised`, the type it was trained as; its documents training stage takes the cap from
  `configs/documents.yaml` (300); its compass stage takes the calibration from the YAML.
- [ ] `bin/generate` can record each `tox` call it would make, argument by argument, when a
  trace file is named. A test runs it with `--dry-run --with-book --retrain`, checks the number
  of recorded calls, and parses each with that CLI's `Args`.
- [ ] The committed reports and figures in Decision 11 are regenerated by `bin/generate`. Every
  difference from `main` is one Decision 11 lists, and the only result numbers that change are
  the documents rate-distortion report's colour-VQ rows and their figure.
- [ ] README, `docs/cli.md` and `docs/design.md` document the config rule, the renamed flags, the
  vocabulary, the dispatcher and the corrected defaults. A doc guard fails on `--metric exact`,
  `--metrics`, the old `--mapper ` flag and `--codebook-path` in README or `docs/`.
  `README.MD:173-176` stops citing the documents report as evidence about inversion. The
  documents rate-distortion examples (README.MD:434, `docs/cli.md:214`) become `bin/generate`'s
  documents command, and the AG News examples (README.MD:180, `docs/cli.md:212`) gain
  `--mapper-type supervised`. `docs/cli.md:53-56` and `:153-154` are corrected.

### Gate

- [ ] `tox` passes on every commit: 100% coverage, all static gates, and the spec 047 test rules.
  `shellcheck` passes on `bin/` in every commit that changes `bin/generate`, as PR CI runs it.
- [ ] The suite's wall time grows by at most 60 s over `main`'s, measured locally.

## Hexagonal Layer Impact

### Domain Layer (`src/colors_of_meaning/domain/`)

No change.

### Application Layer (`src/colors_of_meaning/application/use_case/`)

- `evaluate_use_case.py`, `retrieval_evaluate_use_case.py`, `chance_floor_use_case.py`: take the
  train and test split names (defaults `"train"`, `"test"`).
- `ablation_sweep_use_case.py`: takes the split names and passes them to the `EvaluateUseCase`
  it builds; no longer takes the unread `bits_per_token`.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

- New `ml/distance_calculator_factory.py`: the one distance factory.
- New `dataset/dataset_registry.py`: the dataset registry, display names and the document corpus
  builder.
- `ml/color_mapper_factory.py`: a `load_color_mapper(mapper_type, config, model_path)` helper;
  the dead `None` guards go.
- `ml/pytorch_color_mapper.py`, `structured_pytorch_color_mapper.py`,
  `supervised_pytorch_color_mapper.py`: the training mini-batch comes from
  `config.training.batch_size`.
- `ml/wasserstein_distance_calculator.py`: `metric_name()` is `sinkhorn` when entropic.
- `ml/authorship_scaling_sweep.py`: holds the metric, the `DistanceConfig` and the split names,
  builds its calculator through the factory, and records the distance in its manifest.
- `persistence/json_authorship_scaling_repository.py`: reads and writes the manifest's
  `distance`.
- `observability/json_logging.py`: `configure_logging` can also attach its handler to the
  `__main__` logger.

### Interface Layer (`src/colors_of_meaning/interface/`)

- New `cli/flag_resolution.py`: `FromConfig[T]`, `SampleCap`, the `ConfigPath` marker, and the
  resolver that applies a CLI's config-backed flags and returns the effective config and
  resolved `Args`.
- New `cli/reproduce_command.py`: the reproduce-line renderer.
- `cli/codebook_loading.py`: codebook specs (`grid:`, `learned:`, artifact name), checked
  without creating directories, plus the line-file and encoded-corpus readers.
- `cli/entry_point.py`: `run_cli(main, args_type, args=None, prog=None)` and the `cli_started`
  event.
- `cli/main.py`: the dispatcher.
- 20 CLI modules (all but `encode_lossless`, `decode_lossless` and `visualize_lossless`): the
  registry, factories, resolver and renderer replace their own helpers.
- `api/main.py`: the distance from the factory and config, the fallback grid from config, the
  codebook-size warning, the renamed startup error log, the readiness log's values and the health
  checker's paths.

### Shared Layer (`src/colors_of_meaning/shared/`)

- `synesthetic_config.py`: frozen sections that validate themselves, the strict loader,
  `with_overrides`, the `DistanceMetric`, `DatasetName` and `MapperType` vocabularies, and
  `ExperimentConfigurationError` (moved here from `configuration.py`).
  `synesthetic_config.py` imports nothing from `configuration.py`.
- `configuration.py`: imports the error from `synesthetic_config.py`; artifact defaults stay
  here.

### Outside `src/`

- `configs/*.yaml`, `src/colors_of_meaning/resources/base.yaml`: `output_dim` removed;
  `structured.yaml` gains its `compass` section.
- `bin/generate`: the renamed flags, the stage changes above, and the trace hook.
- `pyproject.toml` (`click` removed; `bin/` and `data/` added to mutmut's `also_copy`), `uv.lock`.
- `README.MD`, `docs/cli.md`, `docs/design.md`, `.specs/ROADMAP.md`.
- `reports/`: the eight reports, two figures and one data file in Decision 11, regenerated.
- `.claude/CLAUDE.md`: Decision 15; needs the owner's approval.

## API Contracts

No route, request or response changes; the OpenAPI snapshot stays byte-identical. Behaviour
changes only when `APP_EXPERIMENT_CONFIG` names a config whose `distance` or `codebook` section
differs from the packaged one: the API then uses that config's metric, smoothing and
regularisation, as the README already says it does.

## CLI Impact

| Change | CLIs |
|---|---|
| `--metric` → `--distance`, `exact` → `wasserstein` | `compass`, `grounding`, `generate` |
| `--metrics` → `--distance` | `ablate` |
| `--mapper structured\|plain` → `--mapper-type unconstrained\|structured\|supervised` | `compass`, `grounding`, `generate` |
| new `--mapper-type` | `encode`, `compress`, `encode_image`, `visualize`, `visualize_corpus` |
| `--mapper-type` checked at parse time | `eval`, `eval_suite`, `ablate`, `rate_distortion`, `train`, `authorship`, `visualize_documents` |
| `--codebook-path` → `--codebook-name` | `eval`, `eval_suite`, `compare_objectives` |
| new `--codebook-name` | `compare` |
| new `--config` (for the distance) | `query`, `decode_image` |
| flags default to the YAML (Decision 2) | `eval`, `eval_suite`, `rate_distortion`, `compare_objectives`, `ablate`, `visualize`, `train`, `authorship`, `visualize_documents`, `compass`, `grounding`, `generate` |
| `--max-samples` / `--train-samples` accept `all` | `eval`, `rate_distortion`, `compare_objectives` |
| `--codebooks` takes specs; new default set | `ablate` |
| `--max-samples` → `--figure-samples` | `visualize` |
| `--figure-split` checked at parse time | `visualize_documents` |
| `--embeddings-path` required | `compress` |
| default `--config` → `configs/structured.yaml` | `generate` |
| default `--dataset-path` → tracked samples | `train`, `encode` |
| refuses `--select-on validation --codebook-mode learned`, and label sentiment with `--source documents` | `train` |
| refuses a scaling manifest computed with another distance | `authorship` |
| new dispatcher | `colors-of-meaning-cli <command>` |

## Dependency Injection

No container change. The API's `container[DistanceCalculator]` registration builds its
calculator through the shared factory from the registered `SynestheticConfig`. The CLIs stay
composition roots; moving them onto a Lagom container is out of scope.

## Observability

- `run_cli` logs `cli_started` with `command` and the parsed `arguments`, under the bound
  correlation id. Under `python -m`, a CLI's own INFO events reach the output; through the
  dispatcher they already do, and each is written once.
- The API's startup log for a config error is named `experiment_config_invalid` and carries the
  path; the loader's errors all reach it now. It logs `codebook_size_mismatch` when the loaded
  codebook's size differs from the config, and its readiness log names the configured metric and
  the served codebook.
- `ablate` logs a warning when a learned palette is larger than the distinct training colours.
- Metrics and tracing are not implemented and not added.

## Evidence from the investigation and trials

The inventories, trial reports and the review are in
`/tmp/claude-1000/s/357483404498/scratchpad/spec048/` (`understand.json`, `trials.json`,
`trial-*.md`, `review.json`). That directory can be cleared on reboot, so this section is the
durable record. The facts this spec relies on:

- **No other committed number moves.** Every flag that duplicates a config field and differs
  from its YAML is passed explicitly by `bin/generate` (eval_suite, both rate-distortion stages,
  compare_objectives, compass, grounding, authorship, visualize_documents, all five train
  stages, generate). Every YAML passed to a stage sets `sinkhorn_reg` to `null` or omits it, so
  "always exact" changes no calculator. Every YAML says `train` and `test` for its splits and 32
  for `batch_size`, so the split and mini-batch fixes change no draw. The documents training
  stage's validation selector already uses Jensen-Shannon on the 16³ grid, which is what
  `documents.yaml` and the default codebook mode give.
- **The documents rate-distortion fix, measured.** Re-running the committed command (`./bin/generate
  --only documents-rate-distortion` at f4f75b1) reproduced `reports/documents_rate_distortion.md`
  byte for byte (apart from the scikit-learn version line, which follows `uv.lock`) and its figure
  pixel for pixel. With the documents projector, the colour-VQ ΔE at 2/4/8/16 bins per axis goes
  from 143.28/34.45/14.39/7.01 to 102.09/33.61/14.52/6.71, and k-NN accuracy from
  0.060/0.040/0.053/0.070 to 0.053/0.077/0.080/0.090 (22 authors, chance 0.045, 300 test
  paragraphs, one seed). gzip, PQ and the Pareto membership do not change. No README or docs
  sentence quotes a number from this report.
- **Mapper types move no number.** Both `projector.pth` and the documents projector give the
  same Lab colours loaded as `unconstrained` or `supervised` (max |ΔLab| = 0, checked on
  `configs/base.yaml`, `agnews_run.yaml` and `documents.yaml`). The type is passed so every
  reproduce line names the type the checkpoint was trained as.
- **Renames change text only.** Re-running the compass and grounding stages with `wasserstein`
  for `exact` changed only the renamed tokens; `story_compass.png` stayed byte-identical.
- **The dispatcher.** All 23 `run_cli` modules expose `main(args)` with one parameter whose type
  is the class their `if __name__ == "__main__": run_cli(...)` guard passes, so
  `typing.get_type_hints` finds it. `semgrep p/default` blocks `importlib.import_module` with a
  computed name, so the command table holds one literal import per command. Parsing only the
  first argument, top-level help took 0.07-0.09 s and left torch out of `sys.modules`, and each
  `<command> --help` matched `python -m` apart from the usage line.
- **The renderer.** A renderer listing the fields that differ from their defaults round-tripped
  for all 23 `Args` types, every `bin/generate` call and 34,500 Hypothesis instances; the
  every-field renderer this spec adopts is covered by the per-command property test. A list item
  starting with `-` cannot be written in argparse syntax; no current value starts with one, and
  the property test keeps them out.
- **The sentinel and the path marker.** `tyro` 1.0.17 parses `--max-samples None` as `None`;
  `tyro.MISSING` makes a flag required, and an `object()` default breaks parsing.
  `Annotated[Optional[T], tyro.conf.DisallowNone]` with a `None` default gives "not given" with
  clean help, for `int`, `float`, `str`, `Literal`, `bool` and lists, and passes mypy. A
  `ConfigPath(...)` object added to that `Annotated` is ignored by `tyro` and read back with
  `typing.get_type_hints(..., include_extras=True)`.
- **`ablate`.** Every codebook pickle under `artifacts/codebooks` is the same 16³ grid. With
  codebooks built from specs, a three-codebook set (two grids and a 4,096-colour k-means palette)
  ran end to end at a 200-sample budget in a directory with no `artifacts/` in about 570 s
  uncached, most of it re-embedding the same sentences, and a 1,000-colour learned palette ran as
  an extra arm. The default budget (`configs/base.yaml`, 12,000 samples) was not run; extrapolated
  from the trial, it takes many hours (about 6-7 h for 9 cells uncached; the default now has 12).
- **The API.** With the packaged config the factory gives the same class and parameters, the API
  tests pass (294 on `main`, 304 with the factory's) and the OpenAPI snapshot hash is unchanged.
- **Test impact.** About 150 tests patch dataset or distance helpers by their CLI-module path, up
  to 257 patch some target in a CLI namespace, and 92 patch `SynestheticConfig` with a `Mock`,
  which `dataclasses.replace` cannot handle. They are rewritten to patch the shared modules and
  to return real configs.

## Out of Scope (recorded follow-ups)

- A documents corpus source in the config schema (`dataset.name: documents` plus the corpus
  options). `configs/documents.yaml` still says `ag_news`, used by no stage that reads it.
- The embedder's model name and device as config fields.
- Saving `max_chroma` in structured checkpoints. A plain buffer would make every existing
  structured checkpoint fail to load, so it needs a compatibility path.
- A sentence-embedding cache for `ablate` and `rate_distortion`, which re-embed the same texts
  at every budget (about 7× faster in the trial). Until then `docs/cli.md` states the default
  `ablate` run's cost.
- Moving the CLIs onto a Lagom container.
- `ApplicationSettings` letting `application.properties` override `.env` (recorded by spec 042).
- `interpretability` reading one `--config` for every topic corpus.
- Retraining the committed projectors (`bin/generate --retrain`).
- `generate` keeps the uncalibrated `generation.drift_threshold` of 25.0: 48.2 is calibrated
  only for `outlines/sample_story.md` under the shipped metric.
- Checking a CLI's loaded codebook against `config.codebook`: CLIs choose codebooks by name, and
  each report states the codebook's size.
- Further consolidation that changes no behaviour: the encoder builders (15 copies), the
  classifier constants `authorship` copies from `eval_suite`, the second corpus readers in
  `visualize_documents` and `visualize_corpus`, the structure-sample cap of 256 in three forms,
  the identical `_provenance_line` in `compass` and `grounding`, and `train`'s second scan of the
  corpus under `--select-on validation`.

## Decisions

### Decision 1: the config rule (owner)

A flag that duplicates a config field is typed `Annotated[FromConfig[T], ConfigPath("section.field")]`,
where `FromConfig[T] = Annotated[Optional[T], tyro.conf.DisallowNone,
tyro.conf.arg(help_behavior_hint="(default: from --config)")]`, with a `None` default. The path
lives in the annotation, so a field cannot be config-backed without one, and a test checks every
path against the schema. One resolver reads the markers, passes each given value to
`SynestheticConfig.with_overrides`, and returns the effective config and the `Args` with every
config-backed field filled in. Everything after it reads only those two objects, so a report can
never print a `None` or a value the run did not use.

A list flag filled from one config field (`rate_distortion --distance` and `--seeds`) carries
`ConfigPath(..., fill_only=True)`: omitted, it becomes `[config value]`; given, it is used as
given and the config is untouched, because a list cannot be written into a scalar field.

Sample caps where "no cap" is a meaningful choice use `SampleCap = Annotated[Union[int,
Literal["all"], None], DisallowNone, ...]`: omitted means the YAML, `all` the whole split. Today
`rate_distortion --max-samples` defaults to 1000 and treats `None` as "whole split", and `eval
--max-samples` cannot ask for the whole split when the YAML sets a cap; `all` serves both. The
resolved `Args` hold `all` whenever the effective cap is `None`, so a rendered line parses back
to them.

`with_overrides` sets exactly the values it is given, `None` included; deciding what was "not
given" is the resolver's job, not the config's.

### Decision 2: which flags are config-backed

| CLI | Flag | Config field |
|---|---|---|
| `eval`, `visualize`, `ablate`, `rate_distortion`, `compare_objectives` | `--dataset` | `dataset.name` |
| `eval`, `eval_suite`, `compare_objectives`, `authorship`, `compass`, `grounding`, `generate` | `--distance` | `distance.metric` |
| `rate_distortion` | `--distance` (a list) | `[distance.metric]` when omitted |
| `eval`, `rate_distortion` | `--max-samples` | `dataset.max_samples` (`SampleCap`) |
| `compare_objectives` | `--train-samples` | `dataset.max_samples` (`SampleCap`) |
| `eval`, `train`, `rate_distortion`, `authorship`, `visualize_documents` | `--paragraphs-per-work` | `dataset.paragraphs_per_work` |
| `rate_distortion` | `--seeds` | `[training.seed]` when omitted |
| `compass` | `--min-beat-chars`, `--drift-threshold`, `--output-path`, `--figure-path` | `compass.*` |
| `grounding` | `--sample`, `--threshold`, `--output-path` | `grounding.sample_path`, `threshold`, `report_path` |
| `generate` | `--model`, `--effort`, `--num-beats`, `--words-per-beat`, `--retry-budget`, `--drift-threshold` | `generation.*` |

Flags keep their names where they differ from the field (`--output-path` for `report_path`,
`--sample` for `sample_path`): the marker makes the link explicit, and renaming them would churn
every caller for no gain. `compare`, `query`, `decode_image`, `visualize` and `train` have no
distance flag and read `distance.metric` directly.

The flags in the last criterion of "Flags over YAML" are not config-backed. Caps on a different
draw mean something else than `dataset.max_samples`. A sweep axis that lists several values
(`ablate --distance`, `compare_objectives --seeds`) keeps its own defaults, because one config
value is not a sweep. `rate_distortion`'s two lists are the exception: when omitted they already
meant the configured seed and a single distance, so filling them from the config keeps their
meaning.

### Decision 3: one distance vocabulary (owner)

`DistanceMetric = Literal["wasserstein", "sinkhorn", "jensen_shannon", "cosine"]` lives in the
shared config module, so the config, the factory and every CLI share it. `compass.metric` and
`grounding.metric` duplicate `distance.metric`, so they are removed and those CLIs read
`distance.metric`. One flag name, `--distance`, sets it everywhere.

`wasserstein` ignores `sinkhorn_reg`; only `sinkhorn` reads it. A `sinkhorn_reg` that is zero,
negative or non-finite is rejected when the section is built, so `sinkhorn` can never quietly
compute exact Earth-Mover. The entropic calculator names itself `sinkhorn`, so audit events and
reports cannot call it `wasserstein`.

### Decision 4: a strict loader, and sections that validate themselves

An authoritative config cannot drop what it does not understand. The loader composes the YAML
first to find duplicate keys and merge keys, rejects unknown sections and keys, and raises
`ExperimentConfigurationError` naming the file and key. Each frozen section checks its own fields
in `__post_init__`, so the loader, `with_overrides`, `dataclasses.replace` and direct
construction share one set of rules, and widens an integer to a float where the field is a float
(`bool` is never accepted as a number):

| Fields | Rule |
|---|---|
| `distance.metric`, `dataset.name`, `structured_mapper.sentiment_source` (`none`, `labels`), `generation.effort` | in the vocabulary |
| `training.seed` | integer in `[0, 2**32)` |
| `codebook.bins_per_dimension` | at least 2 |
| `codebook.num_bins` | `bins_per_dimension` cubed |
| `structured_mapper.num_clusters`, `supervised_mapper.num_classes` | at least 2 |
| `training.learning_rate`, `structured_mapper.max_chroma`, `distance.smoothing_epsilon` | positive and finite |
| `distance.sinkhorn_reg` | `null`, or positive and finite |
| `projector.dropout_rate` | in `[0, 1)` |
| `generation.retry_budget`, `compass.min_beat_chars`, `structured_mapper.alpha`, `beta`, `gamma`, `supervised_mapper.classification_weight`, the three `drift_threshold`/`threshold` fields | at least 0 and finite |
| `dataset.max_samples` | `null` or positive |
| other counts (`embedding_dim`, `hidden_dim_1`, `hidden_dim_2`, `batch_size`, `epochs`, `paragraphs_per_work`, `num_beats`, `words_per_beat`, `outline_max_tokens`, `prose_max_tokens`) | positive |

`train`'s own list of sentiment sources (`SUPPORTED_SENTIMENT_SOURCES`) goes, because the section
now checks the value.

The error moves from `shared/configuration.py` to `shared/synesthetic_config.py`, because
`configuration.py` imports the schema and the reverse import would be circular. Frozen sections
pickle, which the scaling sweep's process pool needs.

`projector.output_dim` is removed rather than validated: the Lab projector's output is 3 by
construction, and no code reads the field.

### Decision 5: where the shared code lives

The distance factory and dataset registry go to `infrastructure/`, beside the existing
`color_mapper_factory.py`, so the API can use the factory too. The vocabularies go to `shared/`,
which every layer may import and which may not import adapters. Helpers only the CLIs need stay
in `interface/cli/`: flag resolution and the renderer in two new modules, and the codebook specs
and file readers in the existing `codebook_loading.py`, following the rule to prefer editing to
creating. None of these modules has a `__main__` guard, so the architecture tests' entry-point
count stays 23.

### Decision 6: one mapper vocabulary

`MapperType = Literal["unconstrained", "structured", "supervised"]`, the factory's names, is the
`--mapper-type` flag everywhere. `compass.mapper` is removed from the schema: the mapper type is
an artifact choice, like the model path, and no other section holds one. `compare_objectives`
keeps building `PyTorchColorMapper` itself because each arm sets `structure_objective` and
`constrain_to_lab`, which the factory does not express; it feeds `structure_objective.md`, so its
construction is not touched. `interpretability` keeps its fixed `structured` type, because its
report reads the structured mapper's lightness, chroma and hue heads.

### Decision 7: one codebook flag

`--codebook-path` holds a name resolved under `artifacts/codebooks`, as `--codebook-name` does.
The three CLIs that call it a path are renamed.

### Decision 8: complete reproduce lines

A line that lists only non-default values reproduces the run only while the defaults stay as
they were when it was written, and this spec itself changes several defaults. The renderer
therefore lists every `Args` field at the value the run used, so a committed line survives later
default changes. It still names the YAML by path, so it reproduces the run together with the
YAML committed at the same commit. Execution-only fields (`authorship --scaling-workers`,
`--refresh-scaling`) are left out because they change how long the run takes, not what it
computes. The lines grow: the `rate_distortion` line from 10 to 20 flags, and the authorship
figure line from 4 to 17.

### Decision 9: the dispatcher (owner)

`interface/cli/main.py` holds a table from command name (the module stem, which is also the tox
env) to a function that imports that module with a literal import. `argparse` parses only the
first argument, so `<command> --help` reaches the command; the rest goes to
`run_cli(module.main, args_type, args=rest, prog="colors-of-meaning-cli <command>")`, where
`args_type` comes from `main`'s type hints. The module has no `__main__` guard, so it is not
counted as a CLI. `click` leaves `[project].dependencies`; it stays in the lock through uvicorn,
huggingface-hub and mutmut.

### Decision 10: fix every bug found (owner)

Every bug in the Overview is fixed. Some need more than a code change:

- The documents rate-distortion stage passes the documents projector. Every stage that loads
  `projector.pth` passes `--mapper-type supervised`, the type `bin/generate` trains it as; no
  number moves.
- The documents training stage drops `--paragraphs-per-work 60`, so `--retrain` rebuilds the
  projector at the configured 300, as the committed one was trained. The evaluation stages keep
  their explicit 60; their tables were measured at that cap.
- The documented documents rate-distortion command becomes `bin/generate`'s, which writes the
  documents report, rather than a command that measures the AG News projector and overwrites the
  AG News report.
- `compress --embeddings-path` becomes required: its default names a file nothing writes, and
  embedding the three-line `data/sample_test.txt` would be too few samples for Product
  Quantization.

`README.MD:173-176` cites the documents report for the inversion diagnosis, which that report
does not run. The sentence is narrowed to the AG News report. The rate-distortion template's
"downstream retrieval accuracy" becomes "k-NN classification accuracy", which spec 027 already
established; it changes line 7 of both reports, which are regenerated anyway.

### Decision 11: which committed files change

Regenerating takes eight `bin/generate` stages (about 3 h 30 min at the last measured times).
The trace and the trials predict:

| File | What changes |
|---|---|
| `reports/eval_results.md` | the reproduce line (`--mapper-type supervised`); the seconds column (timing churn) |
| `reports/interpretability.md` | the reproduce line |
| `reports/rate_distortion.md` | the reproduce line (`--mapper-type supervised`); line 7's wording |
| `reports/structure_objective.md` | the reproduce line |
| `reports/figures/structure_objective.png` | matplotlib's 5-byte version stamp |
| `reports/story_compass.md` | `metric: wasserstein`; the reproduce line |
| `reports/grounding_audit.md` | `(wasserstein)`; the reproduce line (`--mapper-type supervised`) |
| `reports/documents_rate_distortion.md` | the colour-VQ rows; the reproduce line; line 7; the scikit-learn version (lock drift already on `main`) |
| `reports/figures/documents_rate_distortion.png` | the colour-VQ curve and accuracy markers; the version stamp |
| `reports/documents_authorship.md` | line 118's sentence, which now names the manifest's distance (Jensen-Shannon); both reproduce lines |
| `reports/data/authorship_scaling.json` | `"distance": "jensen_shannon"` added; no number changes |

`documents-figures` and `lossless-figures` are not re-run, so their PNGs keep their version
stamps. The no-inversion summary appears in no committed report. Any other difference found at
regeneration is investigated before committing.

### Decision 12: logging every CLI the same way

Under `python -m` (how `tox` and `bin/generate` run every CLI) the command's module is
`__main__`, outside the package logger, so `run_cli` asks `configure_logging` to attach the same
handler to `__main__`. Through the dispatcher the module is imported under its package name, its
events already reach the package handler, and a second handler would write each one twice, so
nothing is attached. `cli_started.command` is the module's own name (from `__spec__.name` under
`python -m`), not `__main__`.

### Decision 13: the API

The API registers its calculator through the factory from the experiment config, and builds its
fallback grid from `config.codebook.bins_per_dimension` (16, as today). Its startup already logs
a config error as a JSON line before re-raising; that event is renamed
`experiment_config_invalid` and gains the path, and the strict loader's errors now all reach it.
A loaded codebook whose size differs from `config.codebook.num_bins` is served with a warning
rather than refused, because the artifact, not the config, decides how documents were encoded.
The readiness log names the configured metric and the served codebook, and the health checker is
built from the runtime artifact paths, which differ from the defaults only if a future change
makes them configurable. README's `APP_EXPERIMENT_CONFIG` sentence is narrowed to what the API
reads: the distance section and the fallback grid.

### Decision 14: `ablate`'s codebooks

A codebook spec is `label=grid:<bins per axis>`, `label=learned:<palette size>` (a k-means
palette, as spec 007 built) or `label=<artifact name>`. A learned palette is fitted on the
sentence embeddings of the same training draw the evaluation uses (`dataset.train_split`,
`dataset.max_samples`, `training.seed`), encoded once in a batch: the classifier quantises
sentence colours, so a palette fitted on document colours would model the wrong distribution.
The default compares a uniform grid with a learned palette at two matched sizes (1,000 and 4,096
colours), which is what the ablation was meant to ask and needs no artifacts. A bad spec, a
duplicate label, a grid below 2 bins per axis and an unknown artifact fail before embedding; a
learned palette larger than the distinct training colours logs a warning when it is fitted, and
the table reports `distinct_colours`.

### Decision 15: `.claude/` edits (needs the owner's approval)

`.claude/CLAUDE.md` lists seven CLIs in its tree (`cli/` line 255), describes the `ml/` and
`dataset/` directories (lines 230-231) without the two new factory modules, and describes
`synesthetic_config.py` without the supervised, compass, generation and grounding sections. All
three are updated. No skill file mentions the renamed flags.

### Decision 16: the authorship scaling sweep's distance

The sweep follows the run's distance, like the rest of `authorship`, rather than keeping a fixed
Jensen-Shannon. The manifest it writes records that distance, and a reused manifest must match
the run, so a committed table can never be presented under another distance's name. The
committed manifest was computed with Jensen-Shannon and `bin/generate` passes
`--distance jensen_shannon`, so it gains that field and no number changes.

### Decision 17: `train`'s validation selector

The selector scores checkpoints on the uniform grid of `codebook.bins_per_dimension` with the
configured metric. A learned palette is fitted from the chosen checkpoint, so it cannot score the
checkpoints that choose it; refitting one per epoch would cost a k-means fit per checkpoint. The
combination is refused before any data loads. No `bin/generate` stage uses it.

## Open Questions

None.

## Verification of the implementation

The implementation was verified on the development VM (aarch64, 8 CPUs) from 2026-12-25 to
2026-12-28, with the tox environments from `uv.lock` and the CI toolchain (tox 4.71.1, tox-uv
1.40.1, uv 0.14.0). One agent implemented each commit test first on its parent's tree. Three more
reviewed it adversarially, one each against this SPEC, the tests and the gate, and a fifth applied
the confirmed findings. The commit's tree was then snapshotted from the working tree.

- **Gate after every commit.** Each commit, and `main` for comparison, was checked out into a
  clean worktree without `artifacts/` and `documents/`, as in CI. Each passed
  `shellcheck -x ./*.sh bin/*` and the full `tox` gate, with every static gate green, coverage at
  100.00% and 4 skipped:

  | Commit | Passed | | Commit | Passed |
  |---|---|---|---|---|
  | `main` | 3,082 | | 8 | 3,616 |
  | 1 | 3,250 | | 9 | 3,683 |
  | 2 | 3,278 | | 10 | 3,765 |
  | 3 | 3,333 | | 11 | 3,809 |
  | 4 | 3,349 | | 12 | 3,826 |
  | 5 | 3,395 | | 13 | 3,873 |
  | 6 | 3,518 | | 14 | 3,880 |
  | 7 | 3,585 | | 15 | 3,890 |

- **CI's own script.** Commits 13 and 15 ran `./bin/test` (ansible-lint, shellcheck, `tox`) in the
  arm64 builder image from a clean clone. Both passed, with 3,873 and 3,890 tests passed and 4
  skipped each at 100%.
- **Suite time.** On a quiet machine, back to back, the gate's pytest step took 55.92 s on
  `main` and 67.56 s on commit 15, 11.64 s more, within the 60 s budget. The gate
  times recorded while the commits were built ran alongside other agents and are not comparable.
- **Regeneration (commit 14).** `./bin/generate` with `--only` for `eval-suite`,
  `interpretability`, `rate-distortion`, `structure-objective`, `compass`, `grounding`,
  `documents-rate-distortion` and `authorship` ran on commit 14's tree, in a worktree with real
  copies of `artifacts/` and `documents/` and the CI toolchain. It took 9,063 s (2 h 31 min):
  eval-suite 4,004 s, structure-objective 3,556 s, rate-distortion 829 s, authorship 402 s,
  interpretability 189 s, documents-rate-distortion 64 s, grounding 10 s and compass 9 s. It
  changed ten files, each as Decision 11 predicts, and nothing else:
  - `eval_results.md`: the reproduce line and the seconds column. Every accuracy, F1, MRR and
    recall is unchanged.
  - `interpretability.md` and `structure_objective.md`: the reproduce line.
  - `rate_distortion.md`: line 7 and the reproduce line.
  - `story_compass.md` and `grounding_audit.md`: `wasserstein` in place of `exact`, and the
    reproduce line.
  - `documents_authorship.md`: line 118 and both reproduce lines.
  - `documents_rate_distortion.md`: line 7, the scikit-learn version (1.9.0 to 1.9.1), the
    reproduce line and the colour-VQ rows. Measured with the documents projector, colour-VQ ΔE at
    3, 6, 9 and 12 bits is 102.09, 33.61, 14.52 and 6.71 (was 143.28, 34.45, 14.39 and 7.01), and
    k-NN accuracy is 0.053, 0.077, 0.080 and 0.090 (was 0.060, 0.040, 0.053 and 0.070). The gzip
    and PQ rows are unchanged.
  - `figures/documents_rate_distortion.png`: the colour-VQ curve and markers.
    `figures/structure_objective.png`: matplotlib's version stamp (3.11.1 to 3.11.2), 5 bytes.

  `reports/data/authorship_scaling.json` gained `"distance": "jensen_shannon"` in commit 3, and
  the regeneration left it as it was.
- **Deviations from the PLAN**, recorded as they were made:
  - Commit 1: each section raises `ExperimentConfigurationError` itself, rather than a
    `ValueError` the loader converts, so every way of building a section gives the same error.
    `{}` still loads as the defaults; only an empty or comment-only file counts as empty.
  - Commit 3: `compare` loads the default codebook for every distance, because the factory needs
    one; it used to skip it for Jensen-Shannon. A manifest whose distance differs from the run's is
    refused by the repository, and earlier by the CLI, before any training.
  - Commit 7: a text flag backed by the config (`compass --output-path` and `--figure-path`,
    `grounding --sample` and `--output-path`, `generate --model`) takes `--x None` as the text
    `None`, because tyro parses `Optional[str]` that way. Every other config-backed flag refuses
    `None` with exit 2. A test pins the five.
  - Commit 8: the mini-batch size enters each mapper as a constructor argument (default 32) that
    the factory fills from `training.batch_size`. The authorship sweep and `compare_objectives`,
    which build mappers outside the factory, read it too.
  - Commit 9: `visualize`'s codebook figure keeps `VisualizeCodebookUseCase`'s injected repository
    rather than `load_codebook`; a missing codebook gives the same error. `grounding`'s default
    `--mapper-type` stays `unconstrained`, as the PLAN says; `bin/generate` passes `supervised`.
  - Commit 10: a learned palette needs at least 2 colours. `train` refuses label sentiment on the
    documents corpus only for the structured mapper, the only one that reads `sentiment_source`.
    The full default `ablate` run was measured at 6,476 s (1 h 48 min) for 12 cells, and 94 s at
    200 samples; this SPEC's 6-7 h estimate came from a trial on a loaded machine.
  - Commit 11: a `None` field renders as `--name None`, which tyro parses back to `None`.
  - Commit 14: the doc test that compares README's and `docs/cli.md`'s documents command with
    `bin/generate` runs a copy of `bin/generate` in a temporary checkout with `--dry-run`.
  - Commit 15: the distance vocabulary is its own `## Distances` section of `docs/cli.md`, and
    each command links to it. `--source` is taken by three CLIs (`train`, `eval`,
    `rate_distortion`) and the six corpus options by five; this SPEC said five for both. README's
    compass example drops `--drift-threshold 48.2`, which the config now carries. New doc tests
    compare the docs' tables with the code.
- **A bug on `main`, found here and not fixed.** Commit 10's full-size `ablate` run scored the
  4,096-colour grid at about 0.42 under every distance. `main` does the same: `eval
  --max-samples 12000` on that grid gives 0.4199. The colour classifier's hnswlib cosine shortlist
  over sparse 4,096-bin histograms is trapped above about 4,373 training documents, where the
  index's entry point sits in a closed island of identical one-hot histograms, and 73% of queries
  then get the same shortlist. An exact sparse cosine shortlist gives 0.8200 and runs faster. The
  committed AG News, IMDB and 20 Newsgroups results use 4,000 documents and are not affected. The
  authorship scaling sweep (5,340 to 25,452 paragraphs) is exposed and has not been measured.
- **Left for the owner.** `EvaluationSample` accepts only `train`, `test` and `validation`, while
  `dataset.train_split` and `test_split` accept any string, so a YAML naming another split fails
  late. Three `.claude/skills/` files are stale and were not edited, because `.claude/` edits need
  approval: `plan/SKILL.md:62` and `specify/SKILL.md:66` say "Click/tyro CLI commands", and
  `self-documenting-refactor/references/refactoring-examples-from-codebase.md:421-426` quotes API
  code commit 4 deleted.
