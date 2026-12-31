# Design

## Overview

Text is mapped to color and documents are represented as color distributions. A sentence
embedding is projected into CIE Lab, quantized against a fixed palette, and a document becomes a
histogram over that palette. Comparison is then a distance between distributions. Evaluation
ranks every training document by the histogram distance, and the corpus-search commands and the
API rank the whole corpus by it. The approach is named for synesthesia: one modality, text,
represented through another, color.

Two independent paths share the repository and share almost no machinery:

- a **lossy semantic path**, `text → embedding → projector → Lab → palette code → histogram`, at
  an exact 1024:1 compression ratio per sentence code, used for classification, retrieval,
  interpretation, and visualization. A document is a list of codes, about 25 bits on AG News, so
  per document the saving is about 490× there and smaller on longer documents;
- a **lossless codec**, `text → DEFLATE → CRC-framed pages → A4 color barcode`, which involves no
  model at all and returns the exact bytes.

## Architecture

Hexagonal architecture (ports and adapters) with domain-driven design. The dependency rules below
are enforced by `pytest-archon` tests, not by convention:

| Layer | May import from | Responsibility |
|---|---|---|
| `domain` | `shared` only | Entities, value objects, and the port interfaces (ABCs). No frameworks, no I/O |
| `application` | `domain`, `shared` | Use cases that orchestrate domain services, dependencies injected |
| `infrastructure` | `domain`, `application`, `shared` | Adapters implementing the ports |
| `interface` | all | FastAPI controllers with Pydantic DTOs, and `tyro` CLIs |
| `shared` | — | Configuration, Lab utilities, determinism, corpus and outline parsing |

### Ports and their adapters

The domain declares an interface; infrastructure supplies the implementation. This is what keeps
`scikit-learn`, `scipy`, `torch`, `POT`, `hnswlib`, `Pillow`, `matplotlib`, and the Anthropic SDK
out of the domain layer entirely.

| Port (`domain/service/`) | Adapters (`infrastructure/`) |
|---|---|
| `ColorMapper` | `pytorch_color_mapper`, `structured_pytorch_color_mapper`, `supervised_pytorch_color_mapper` |
| `DistanceCalculator`, and the `NearestReferenceSearch` it builds | `wasserstein`, `jensen_shannon`, `cosine_histogram`; the domain's exhaustive search is the default, and the Jensen-Shannon, cosine, lower-bounded Earth-Mover and Sinkhorn searches are prepared ones |
| `Classifier` | `color_histogram_classifier`, `document_color_classifier`, `tfidf_classifier`, `hnsw_classifier` |
| `Retriever` | `color_histogram_retriever`, `document_color_retriever`, `embedding_retriever` |
| `CompressionBaseline` | `color_vq`, `gzip`, `pq` |
| `MetricsCalculator` | `sklearn_metrics_calculator` |
| `StructurePreservationEvaluator`, `AxisAssociationEstimator`, `InterpretabilityReferences` | `structure_preservation_evaluator`, `sklearn_interpretability_evaluator`, `sklearn_interpretability_references` |
| `FigureRenderer`, `DocumentImageRenderer`, `DataImageCodec` | `matplotlib_figure_renderer`, `pillow_document_image_renderer`, `pillow_data_image_codec` |
| `ColorCodebookFactory` | `learned_color_codebook_factory` (k-means), plus the uniform grid on the entity |
| `ConcretenessLexicon` | `tsv_concreteness_lexicon` (the bundled placeholder list, offline), `glasgow_concreteness_lexicon` (the Glasgow Norms, fetched and checksummed) |
| `TextGenerator` | `anthropic_text_generator_adapter` |
| `ColorCodebookRepository`, `DatasetRepository`, `AuthorshipScalingRepository` | file, in-memory, JSON, and the four dataset adapters |

Use cases receive their collaborators through their constructors and depend on the abstractions,
so a test can substitute any adapter. A [Lagom](https://github.com/meadsteve/lagom) container
composes the API once, at import in `interface/api/main.py`; each CLI wires its own adapters at
its entry point.

Logging is the observability surface; there is no metrics or tracing backend. The correlation ID
lives in a context variable in `shared/correlation_id`, so any layer can read it without importing
infrastructure. `infrastructure/observability/json_logging` formats the `colors_of_meaning`
logger's records as JSON lines on stderr and stamps each with the current ID; it attaches one
handler to that logger and leaves the root logger alone. Every CLI starts through
`interface/cli/entry_point.run_cli`, which configures logging, binds one ID for the run and logs
one `cli_started` event with the command's name and its parsed arguments. A CLI run as a script
(`python -m`, as `tox` and `bin/generate` run every CLI) is the `__main__` module, whose logger
sits outside `colors_of_meaning`, so `run_cli` attaches the same handler to the `__main__` logger
as well, and `cli_started` names the command from the module's spec rather than `__main__`. A CLI
imported under its package name gets no second handler, so each event is written once either
way. The API binds one ID for its startup, and `interface/api/correlation_id_middleware` binds one per
request, taken from a valid `X-Correlation-ID` header or generated, and echoes it in the response,
except on an unhandled-error 500.

### Shared factories

Each CLI builds its own adapters at its entry point, but a builder more than one command needs
lives in one place, so every command accepts the same names, raises the same errors and builds the
same thing:

- `infrastructure/ml/distance_calculator_factory`:
  `create_distance_calculator(metric, codebook, distance_config)` builds every colour-histogram
  distance, for the CLIs and for the API's container, from one vocabulary: `wasserstein` (always
  exact Earth-Mover), `sinkhorn` (the only entropic one, reading `distance.sinkhorn_reg`, or 1.0
  when it is null), `jensen_shannon` and `cosine` (both reading `distance.smoothing_epsilon`).
- `infrastructure/dataset/dataset_registry`: `create_dataset_repository(name)` maps `ag_news`,
  `imdb` and `newsgroups` to their adapters and builds only the one asked for, because the
  20 Newsgroups adapter fetches its dataset in its constructor; `create_document_corpus(options)`
  builds the authored corpus from its six options; the display names the commands print sit beside
  them.
- `infrastructure/ml/color_mapper_factory`: `load_color_mapper(mapper_type, config, model_path)`
  builds the mapper `unconstrained`, `structured` or `supervised` names from the config and loads
  its weights, so a command that loads a projector can load any of the three. `compare_objectives`
  builds its arms itself, because each sets a structure objective and a Lab head the factory does
  not express, and `interpretability` always loads the structured mapper, whose heads its report
  reads.
- `interface/cli/codebook_loading`: loads a codebook by name from `artifacts/codebooks`, parses
  `ablate`'s codebook specs (`label=grid:<bins>`, `label=learned:<size>`, `label=<artifact>`) and
  checks them before any text is embedded, and reads line-delimited text files and
  encoded-document pickles.
- `interface/cli/flag_resolution`: the config rule, below.
- `interface/cli/reproduce_command`: writes every committed report's reproduce line,
  `tox -e <command> -- <flags>`, with every flag at the value the run used, each token
  shell-quoted, except the flags a command declares execution-only (`authorship`'s
  `--scaling-workers` and `--refresh-scaling`).
- `interface/cli/entry_point` and `interface/cli/main`: `run_cli` starts every command, and `main`
  is the `colors-of-meaning-cli` dispatcher, a table from each command's name to a function that
  imports its module by a literal name, so `colors-of-meaning-cli <command> [flags]` runs the
  command as `tox -e <command> -- [flags]` does.

Architecture tests keep it so: a module under `interface/` that imports a concrete distance
calculator or a dataset adapter fails the suite, and so does a dispatcher table that differs from
the modules started through `run_cli`.

### The experiment config

`shared/synesthetic_config` holds `SynestheticConfig`, ten frozen sections (projector, codebook,
training, distance, dataset, structured mapper, supervised mapper, compass, generation,
grounding), and each section checks its own fields when it is built, so the YAML loader,
`with_overrides`, `dataclasses.replace` and direct construction share one set of rules. The loader
is strict: it composes the YAML first to reject duplicate and merge keys, then rejects an empty
document, an unknown section or key, a value of the wrong type and a non-finite number, and raises
`ExperimentConfigurationError` naming the file and, where there is one, the key. The
`DistanceMetric`, `DatasetName` and `MapperType` vocabularies are `Literal` types in the same
module, which every layer may import, so the schema, the factories and the flags share them.

A CLI flag that sets the same value as a config field says so in its annotation,
`Annotated[FromConfig[T], ConfigPath("section.field")]`. `FromConfig[T]` is an optional type whose
`None` cannot be written on the command line (a typed flag refuses it, a text flag reads it as
text), so "not given" can only mean the flag was omitted, and its help reads
`(default: from --config)`. `resolve_flags(args, config)` writes each given single-value flag into
the config with `with_overrides` (a fill-only list, `rate_distortion --distance` or `--seeds`, is
used as given and leaves the config untouched), fills each omitted flag from the result, and
returns the resolved config and flags, which are all the command reads afterwards. An explicit
flag therefore wins, the YAML fills the rest, and the schema default fills what the YAML leaves
out. A test fails when a declared path names no schema field, and `docs/cli.md` lists the
config-backed flags.

## Module map

```
colors_of_meaning/
  domain/
    model/            LabColor, ColorCodebook, ColoredDocument, EvaluationSample,
                      EvaluationResult, RetrievalEvaluation, AblationResult,
                      RateDistortionPoint, InterpretabilityReport, NarrativeArc,
                      GroundingReport, AuthorshipReport, BookSpecification,
                      GeneratedBook
    repository/       ColorCodebookRepository, DatasetRepository,
                      AuthorshipScalingRepository
    service/          the ports listed above, plus CellGeometry and DataPayload
    health/           HealthChecker, HealthStatus
  application/
    use_case/         train, encode, compare, compress, compression comparison,
                      query by palette, evaluate, retrieval evaluate, evaluation
                      suite, ablation sweep, rate-distortion sweep,
                      interpretability, grounding, narrative arc, book
                      generation, authorship report, visualization, image codecs,
                      health
  infrastructure/
    ml/               color mappers and their factory, codebook factory,
                      compression baselines, distance calculators and their
                      factory, concreteness lexicon, scaling sweep
    dataset/          AG News, IMDB, 20 Newsgroups, document corpus, seeded
                      sampler, dataset registry
    embedding/        sentence-transformers adapter
    evaluation/       classifiers, retrievers, metrics, structure preservation,
                      interpretability, checkpoint selection
    generation/       Anthropic text generator
    visualization/    matplotlib figures, Pillow document images, Pillow data codec
    persistence/      file codebook repository, JSON scaling manifest, in-memory
    observability/    JSON-lines log formatter, correlation-ID filter, logging setup
    system/           health checks
  interface/
    api/              FastAPI app, correlation-ID middleware, health and
                      palette-query controllers, Pydantic DTOs
    cli/              one tyro module per command (see docs/cli.md), each started
                      through entry_point.run_cli; the colors-of-meaning-cli
                      dispatcher, flag resolution, the reproduce-line renderer,
                      codebook and input loading
  shared/             configuration, synesthetic config, Lab utilities, determinism,
                      correlation ID, document corpus parsing, outline parsing
```

## Design rationale

**Why CIE Lab.** It is perceptually uniform, so Euclidean distance approximates perceived color
difference. That makes a distance between colors meaningful rather than arbitrary, which is what
makes a distance between color *distributions* a candidate stand-in for semantic distance; how
much semantic structure the projection keeps is measured, not assumed (see Limitations). Its three
axes also map naturally onto the interpretable axes the structured mapper targets.

**Why 4,096 colors.** 16 bins per dimension is fine enough to separate meanings and coarse enough
to keep the code at 12 bits, giving the exact 1024:1 ratio against a 12,288-bit embedding. The
rate–distortion sweep measures what other budgets cost: mean ΔE falls steeply from 3 to 9 bits, and
under exact Earth-Mover distance downstream accuracy rises up to 9 bits and is 0.7997 at 12 against
0.7990 at 9. It falls at 12 only under Jensen-Shannon, which saturates on the disjoint supports of a
~3-hot histogram, so that drop is a property of the metric rather than of the budget.

**Why a neural projector.** The mapping from semantic space to perceptual space is learned rather
than hand-specified, and the bottleneck architecture (384→128→64→3) enforces the compression. The
default training objective distils the embedding cosine-similarity matrix into the cosine similarity
of batch-mean-centred Lab outputs; the objective is an injected seam, so a ranking or correlation
criterion over Lab distances can be swapped in and measured. The supervised variant optimizes a
class-contrastive loss plus a classification head, which is discarded afterwards.

**Why a histogram.** A document as a bag of colors is orderless, like a bag of words, and is already
a normalized probability distribution, so it works directly with Wasserstein and Jensen-Shannon
distances. It also survives aggregation in a way a mean of sentence colors does not: averaging Lab
across sentences cancels chroma through `sqrt(a² + b²)`, which destroys the axis trained toward
concreteness. A mean
of sentence colors is not one color for the whole text, though. The evaluation's whole-document
controls map each document's whole-text embedding to one color. Stored as three float32, that color
is not distinguishable from the histogram in classification on any task measured; stored as its
12-bit palette code, and voting differently from the histogram, it scores above the histogram on
IMDB (56.73% against 53.43%) and is not distinguishable from it on AG News or 20 Newsgroups. On the
authorship corpus it scores 14.70% against the histogram's 10.98%, a difference within the noise
of a 22-work test set.

**Why Wasserstein-1.** Earth-Mover distance over a perceptual ground cost respects the geometry of
the palette: moving mass between two similar colors is cheap and between distant colors is
expensive, which bin-index distance would miss entirely. It is computed with a Euclidean Lab
ground cost via `ot.emd2` and no final square root; squaring the ground cost and taking a final
root would give the order-2 variant instead. In evaluation it ranks every training document;
between two one-color documents it reduces to the Euclidean Lab distance the single-color controls
rank by.

**Why exact transport is cheap.** A document uses few of the 4,096 colors — an AG News document
about two on average — so the transport problem is solved over the colors the two documents
actually use. The ground cost is built per pair from those colors' Lab coordinates, with the cost
from a color to itself set to zero, and each side's used mass is renormalized before the solve.
Values match a solve over the full palette to about 1e-13, and no 4,096×4,096 cost matrix is
stored. The cost grows with the number of colors in play, so it stays small for the sparse
histograms the evaluations compare: one AG News distance takes about 0.1 ms on the development VM.

**Why exact search is affordable.** Color k-NN ranks every training document exactly, and a
distance tie goes to the earlier training document. Identical histograms are scored once. Under
Jensen-Shannon and cosine distance a query is scored against every distinct training histogram in
one vectorised pass. Under Earth-Mover distance two lower bounds prune the search: the
axis-marginal bound, the Euclidean norm of the one-dimensional Earth-Mover distances along L, a
and b, and the relaxed Earth-Mover distance, the costlier of moving each side's mass to its
nearest color on the other side. Documents are scored in ascending order of the larger bound, and
the search stops at the first whose bound exceeds the k-th distance by more than 1e-4, a margin
about 13 times the floating-point error of the ground cost, so the result equals scoring every
document. Sinkhorn is the exception: it scores only the training documents whose histograms are
among the max(k, 100) nearest distinct histograms by exact Earth-Mover distance, so its ranking is
approximate.

## Evaluation strategy

**Datasets.** AG News (4-class topic), IMDB (binary sentiment), 20 Newsgroups (20-class topic),
and an authored document corpus where the author is the label and whole works are held out.

**Baselines and controls.** Every method runs at the same sample budget and seed on each dataset,
beside an exact chance row:

- the color histogram, ranking every training document by the histogram distance;
- two whole-document controls, one color (three float32) or one 12-bit code per document from
  the document's whole-text embedding, ranking every training document by Euclidean Lab distance
  and voting over every document at or within the k-th nearest distance;
- TF-IDF, a 5,000-term vocabulary feeding logistic regression;
- the full embedding, one 384-dim whole-text vector per document under HNSW k-NN (`hnswlib` —
  FAISS-free and ARM64-safe), whose L2 ranking of unit vectors is a cosine ranking.

The bits column is each method's representation size per document, measured from the fitted
classifier, so the methods are compared at equal sample budgets, not equal bit budgets. No quantizer
of the embedding at the color code's size has been compared yet.

**Metrics.** Accuracy and macro-F1 for classification; label-based recall@k and MRR truncated at
depth 10 for retrieval, which `eval_suite` reports beside the exact expectation under a uniformly
random ranking; a difference smaller than 2·√(SE₁² + SE₂²) between two rows is reported as not
distinguishable at that test size, except on the authorship corpus, whose 1,320 test paragraphs
come from 22 works, one per author, so its differences are read against the noise of a 22-work
test set instead; bits per document for representation size and bits per token for
compression; ΔE and MSE for distortion; Spearman rank correlation for structure preservation;
adjusted mutual information (AMI) for hue and point-biserial or Spearman correlation for lightness
and chroma.

**Falsifiability.** Each color axis is scored on 4,000 held-out documents against a signal that is
not its own training target where one exists: hue against the gold topics of AG News and 20
Newsgroups, chroma against the Glasgow concreteness norms rather than the placeholder list it was
trained on, and lightness against the IMDB sentiment label. Every score sits beside the 97.5th
percentile of 50 untrained networks of the same architecture, a label-free reference (the
embedding's top three principal components read as Lab) and what the full embedding holds about
the same signal. Instead of a verdict, each row states three facts: whether its interval clears the
untrained networks, whether it beats the label-free reference, and, for lightness and chroma,
whether the claimed signal is the strongest of sentiment, concreteness and length. A fact that does
not hold is reported, not dropped (`reports/interpretability.md`).

**Determinism.** Training honours a configured seed and regenerates bit-identical weights on the
reference environment. Evaluation is deterministic given fixed weights: color rows rank exactly
with no index, the hnsw baseline's index is built seeded and single-threaded, the forward pass is
deterministic and EMD is exact. Reported figures carry a stated tolerance.

## Limitations

- The 384→3 projection is lossy by construction, so fine semantic distinctions collapse into
  nearby colors. The held-out structure-preservation correlation of the shipped projector is
  ρ = −0.3811: real structure survives the projection to Lab, and a meaningful share does not.
  How much of that share the bottleneck actually costs is
  measured rather than assumed: an untrained projector floors at ρ = −0.0781 and an untrained PCA-3
  reaches −0.3263, while training on the reported metric reaches −0.5196, so a large part of the
  residual belonged to the training objective — `reports/structure_objective.md`.
- In classification every color row, the histogram and both single-color controls, trails
  TF-IDF and the full embedding on every dataset measured, and one color per document is not
  distinguishable from the histogram.
- The controls may be favored: both shipped projectors were trained with labels on whole-text
  embeddings, which is what the controls feed them, while the histogram feeds them sentences. The
  documents projector's checkpoint was also selected on the validation accuracy of one code per
  paragraph, and every authorship reference paragraph was in its training set. Truncation cuts the
  other way: the whole-text rows see at most 256 word-pieces of a document, the histogram every
  sentence. Neither effect is measured.
- Color evaluation keeps each training document's dense 4,096-bin histogram, so the per-document
  saving is not realised in memory.
- The committed projector is trained on AG News; transfer to sentiment is weak and to 20-class
  topic modest. Per-dataset retraining is not done.
- Sentence splitting is simplistic and would benefit from proper tokenization.
- No online learning or incremental index updates.
- English only, via the sentence-transformers model in use.
- The A4 semantic image round-trips only approximately on the full palette, because it includes
  out-of-gamut Lab points that `lab_to_rgb` clips.

## Future work

- Make the axes carry their meanings (the recipe follow-up recorded in spec 045). Lightness tracks
  sentiment specifically; hue carries topic when trained on the corpus, and less than the
  angle of the embedding's top two principal components; chroma carries a weak concreteness signal
  that tracks sentiment and length more strongly. Rebalancing the loss weights, training chroma on
  real norms and a selection rule that waits for hue to learn are the open steps.
- Per-dataset projectors, and a projector trained jointly across datasets.
- Remaining ablations: continuous Lab against quantized bins, histogram against histogram plus
  temporal statistics, and a
  quantizer of the embedding at the same size, such as a 4,096-centroid k-means code, scored on
  task accuracy. The distance ablation (Wasserstein against Jensen-Shannon against cosine) and the
  codebook ablation (a uniform grid against a k-means palette at matched 1,000 and 4,096 colours)
  are implemented in `ablate`. Its default run re-embeds every document in every one of its 12
  cells and took 1 h 48 min on an 8-core CPU; `docs/cli.md` gives the measurement.
- Other perceptual modalities: sound, touch, taste.
- Hierarchical color spaces for variable-resolution encoding.
- Integration with a vector database for large-scale retrieval.
- Print-and-scan robustness for the lossless codec: fiducials, color calibration, and error
  correction are out of scope for the current version.
