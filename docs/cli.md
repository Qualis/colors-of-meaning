# Command reference

Every command runs through a tox environment:

```bash
tox -e <environment> -- [flags]
```

The CLIs are [`tyro`](https://brentyi.github.io/tyro/) dataclasses, so `--help` is generated from
the source and is always authoritative:

```bash
tox -e eval -- --help
```

Flags are the dataclass fields with underscores written as dashes (`max_samples` →
`--max-samples`). Booleans are switches: `--compare-baselines`, `--with-accuracy`,
`--refresh-scaling`, `--deterministic`. List flags take repeated values: `--budgets 2 4 8 16`.

Every environment below is documented with its purpose and principal flags. Defaults are shown in
parentheses; where a default names an artifact, that artifact comes from a previous `train` run. A
default written "the configured `section.field`" comes from the experiment config, as
[Config and flags](#config-and-flags) describes. Every command also runs as
`colors-of-meaning-cli <command> [flags]`, through the [dispatcher](#cli).

---

## Config and flags

Every command except `encode_lossless`, `decode_lossless` and `visualize_lossless` reads an
experiment config, the YAML file its `--config` flag names. The loader is strict: a file that is
empty, not UTF-8, malformed or not a mapping of sections, a null section, an unknown section or
key, a duplicate key, a YAML merge key, a value of the wrong type (a boolean where a number
belongs included), a non-finite number, or a value outside its field's rule stops the command with
`ExperimentConfigurationError`, naming the file and, where there is one, the key:

```text
configs/x.yaml: distance.metric: must be one of wasserstein, sinkhorn, jensen_shannon, cosine (got 'exact')
```

The rules sit on the config's sections in `shared/synesthetic_config.py`: a `dataset.name` of
`ag_news`, `imdb` or `newsgroups`, a seed in `[0, 2**32)`, at least 2 grid bins per axis with
`codebook.num_bins` their cube, a `distance.sinkhorn_reg` that is `null` or positive, and so on.

**The rule.** A flag that sets the same value as a config field is config-backed, and its value
comes from the first of:

1. the flag, when it is given;
2. the YAML's value for the field;
3. the schema default, when the YAML leaves the field out.

`--help` shows a config-backed flag's default as `(default: from --config)`. A command resolves its
flags once, before it loads any data or model: each given flag, except the fill-only lists below,
is written into the config and passes the same checks as the YAML (`--max-samples 0` stops the run
with `--max-samples: must be positive (got 0)`), and each omitted flag is filled in from the
result. From then on the command reads only the resolved config and flags, so the reproduce line a
run writes into its report lists every flag at the value the run used. `authorship` leaves out
`--scaling-workers` and `--refresh-scaling`, which change how long its run takes, not what it
computes.

**Sample caps.** `--max-samples` on `eval` and `rate_distortion` and `--train-samples` on
`compare_objectives` take a positive number or `all`, the whole split, whatever the YAML says. When
the run has no cap, from `all` or from `dataset.max_samples: null`, the resolved flag and the
reproduce line read `all`.

**Fill-only lists.** `rate_distortion --distance` and `--seeds` take several values but fill from
one config field. Omitted, each becomes a one-element list of the configured `distance.metric` or
`training.seed`; given, the list is used as given and the config is left as it is, so its values
are not checked against that field's rule.

**Writing `None`.** A typed config-backed flag (a number, a name from a vocabulary, a list) refuses
`None` when the flags are parsed, so the only way to take the config's value is to omit the flag. A
text flag takes `None` as text: `compass --output-path None` writes a file named `None`, and
`generate --model None` asks for a model of that name. The text flags are `compass --output-path`
and `--figure-path`, `grounding --sample` and `--output-path`, and `generate --model`.

### Default configs

| Default `--config` | Commands |
|---|---|
| `configs/base.yaml` | `train`, `encode`, `compare`, `query`, `compress`, `eval`, `ablate`, `rate_distortion`, `compare_objectives`, `visualize`, `visualize_corpus`, `encode_image`, `decode_image`, `grounding` |
| `configs/agnews_full.yaml` | `eval_suite` |
| `configs/interpretability.yaml` | `interpretability` |
| `configs/documents.yaml` | `authorship`, `visualize_documents` |
| `configs/structured.yaml` | `compass`, `generate` |

### Config-backed flags

| Flag | Config field | Commands |
|---|---|---|
| `--dataset` | `dataset.name` | `eval`, `visualize`, `ablate`, `rate_distortion`, `compare_objectives` |
| `--distance` | `distance.metric` | `eval`, `eval_suite`, `compare_objectives`, `authorship`, `compass`, `grounding`, `generate` |
| `--distance` (a list) | `distance.metric`, fill-only | `rate_distortion` |
| `--seeds` (a list) | `training.seed`, fill-only | `rate_distortion` |
| `--max-samples` (a sample cap) | `dataset.max_samples` | `eval`, `rate_distortion` |
| `--train-samples` (a sample cap) | `dataset.max_samples` | `compare_objectives` |
| `--paragraphs-per-work` | `dataset.paragraphs_per_work` | `train`, `eval`, `rate_distortion`, `authorship`, `visualize_documents` |
| `--min-beat-chars` | `compass.min_beat_chars` | `compass` |
| `--drift-threshold` | `compass.drift_threshold` | `compass` |
| `--output-path` | `compass.report_path` | `compass` |
| `--figure-path` | `compass.figure_path` | `compass` |
| `--sample` | `grounding.sample_path` | `grounding` |
| `--threshold` | `grounding.threshold` | `grounding` |
| `--output-path` | `grounding.report_path` | `grounding` |
| `--model` | `generation.model` | `generate` |
| `--effort` | `generation.effort` | `generate` |
| `--num-beats` | `generation.num_beats` | `generate` |
| `--words-per-beat` | `generation.words_per_beat` | `generate` |
| `--retry-budget` | `generation.retry_budget` | `generate` |
| `--drift-threshold` | `generation.drift_threshold` | `generate` |

`generate` reads none of the `compass` section: its report and figure paths are its own flags.

### Flags the config does not set

A flag that caps a different draw from `dataset.max_samples`, or a sweep axis that lists several
values, keeps its own default whatever the YAML says:

| Flag | Commands | What it sets |
|---|---|---|
| `--max-samples` | `interpretability` | the test documents per dataset |
| `--figure-samples` | `visualize` | the documents drawn for a figure |
| `--max-figure-samples` | `visualize_documents` | the paragraphs drawn from `--figure-split` |
| `--budget`, `--budgets` | `eval_suite` | the sample budget of each dataset |
| `--budget` | `compare_objectives` | the downstream sample budget |
| `--datasets`, `--methods` | `eval_suite` | sweep axes |
| `--topic-datasets` | `interpretability` | a sweep axis |
| `--codebooks`, `--distance` | `ablate` | sweep axes |
| `--seeds`, `--downstream-seeds` | `compare_objectives` | sweep axes |

### Authored-corpus flags

The authored corpus is `documents/<author>/<work>.txt`, with the author as the label. Three
commands choose it with `--source documents`; `authorship` and `visualize_documents` always read it.

| Flags | Commands |
|---|---|
| `--source` (`dataset`) — or `documents` | `train`, `eval`, `rate_distortion` |
| `--documents-dir` (`./documents`), `--min-paragraph-chars` (`200`), `--paragraphs-per-work` (the configured `dataset.paragraphs_per_work`), `--split-strategy` (`work`, or `paragraph`), `--validation-fraction` (`0.2`), `--test-fraction` (`0.2`) | `train`, `eval`, `rate_distortion`, `authorship`, `visualize_documents` |

---

## Distances

One vocabulary names every colour-histogram distance, in `distance.metric` and in every
`--distance` flag (`DistanceMetric` in `shared/synesthetic_config.py`), and one factory builds
each of them, for every command and for the API (`create_distance_calculator` in
`infrastructure/ml/distance_calculator_factory.py`):

| Name | Distance | Config it reads |
|---|---|---|
| `wasserstein` | exact Earth-Mover distance over a Euclidean Lab ground cost, solved over the colours the two documents use | none: `distance.sinkhorn_reg` is ignored |
| `sinkhorn` | entropic (Sinkhorn) Earth-Mover distance, the only approximate one; its colour k-NN ranks only the training documents whose histograms are among the max(k, 100) nearest distinct histograms by exact Earth-Mover distance | `distance.sinkhorn_reg`, or `1.0` when it is `null` |
| `jensen_shannon` | Jensen-Shannon distance between the smoothed histograms | `distance.smoothing_epsilon` |
| `cosine` | cosine distance between the smoothed histograms | `distance.smoothing_epsilon` |

A name outside the vocabulary is refused when the flags are parsed, or when the YAML is loaded.
Only `sinkhorn` is entropic, so a report that names `wasserstein` measured exact Earth-Mover
distance, and the entropic calculator names itself `sinkhorn` in its log events.

`eval`, `eval_suite`, `compare_objectives`, `authorship`, `compass`, `grounding` and `generate`
take one `--distance`, config-backed. `rate_distortion` takes a list filled from the config, and
`ablate` a list of its own. `compare`, `query`, `decode_image`, `visualize` and `train` have no
distance flag and read `distance.metric`; `train` scores checkpoints with it under
`--select-on validation`, over the uniform grid of `codebook.bins_per_dimension`. The API reads
the `distance` section of its own experiment config.

---

## Core pipeline

### `train`

Train the embedding-to-color projector and build its codebook. Prints the
structure-preservation correlation and, with `--select-on validation`, selects the best
checkpoint on a held-out split.

```bash
tox -e train -- --config configs/base.yaml --dataset-path data/sample_train.txt
tox -e train -- --config configs/agnews_run.yaml --mapper-type supervised
tox -e train -- --config configs/interpretability.yaml --mapper-type structured \
  --output-model artifacts/models/structured_projector.pth --output-codebook interpretability_codebook
```

- `--config` (`configs/base.yaml`) — experiment configuration
- `--mapper-type` (`unconstrained`) — `unconstrained`, `structured`, or `supervised`
- `--dataset-path` (`data/sample_train.txt`, a committed five-line smoke run) — line-delimited
  corpus for the unconstrained mapper. The structured and supervised mappers load the configured
  dataset (`dataset.name`) instead, and the structured mapper uses its labels as sentiment only
  when `structured_mapper.sentiment_source: labels` is set
- `--output-model` (`artifacts/models/projector.pth`), `--output-codebook` (`codebook_4096`)
- `--codebook-mode` (`uniform`) — `uniform` fixed Lab grid, or `learned` k-means palette; any other
  value is refused when the flags are parsed. `--select-on validation` cannot be combined with
  `learned`, because the palette is fitted only after the checkpoint is chosen
- `--deterministic` (off) — `torch.use_deterministic_algorithms(True)` for stricter cross-run
  reproducibility, at some cost in speed
- `--select-on` (`structure`) — select the checkpoint on the structure metric or on `validation`
- `--selection-train-samples` (`300`), `--selection-validation-samples` (`150`), `--selection-k` (`5`)
- `--source` (`dataset`) and the other [authored-corpus flags](#authored-corpus-flags). With
  `--source documents` the structured mapper refuses `structured_mapper.sentiment_source: labels`,
  because the corpus labels are authors, not sentiment

The structured mapper trains a multi-objective loss: angular hue loss, MSE lightness, MSE chroma,
weighted by alpha/beta/gamma from the config. Hue targets are k-means clusters placed around the
hue circle in the order of their centroids' first principal component, so the two ends of that
order sit 22.5° apart; lightness comes from dataset sentiment labels when
`structured_mapper.sentiment_source: labels` is set, and chroma from the bundled placeholder
concreteness list (`concreteness_placeholder.tsv`, 65 hand-written words). Without those inputs
each head falls back to a constant target and learns no signal. `interpretability` measures what
each axis carries. The supervised mapper adds `classification_weight × CrossEntropyLoss` to
the projection loss and discards its classification head after training.

### `encode`

Encode a dataset split to color histograms and persist them for query, comparison, or image
rendering.

```bash
tox -e encode -- --config configs/base.yaml --split test
```

- `--config` (`configs/base.yaml`), `--split` (`test`), `--dataset-path` (`data/sample_test.txt`,
  committed)
- `--model-path` (`artifacts/models/projector.pth`), `--mapper-type` (`unconstrained`) — the type
  the projector was trained as: `unconstrained`, `structured`, or `supervised`
- `--codebook-name` (`codebook_4096`), `--output-path` (`artifacts/encoded/test_documents.pkl`)

### `compare`

Find the nearest documents to one query document in an encoded corpus, by color distance.

```bash
tox -e compare -- --config configs/base.yaml --k 5
```

- `--encoded-documents` (`artifacts/encoded/test_documents.pkl`), `--query-index` (`0`), `--k` (`5`)
- `--codebook-name` (`codebook_4096`) — the codebook the corpus was encoded with; the config's
  `distance` section chooses the distance over it

### `query`

Retrieve documents matching a color distribution given directly as Lab colors with weights. The
palette is quantized into a histogram and ranked by the distance the config's `distance.metric`
names: `wasserstein`, exact Earth-Mover, under the default `configs/base.yaml`. The same query is
available at `POST /query/palette` when the API is running.

```bash
tox -e query -- \
  --palette-json '[{"l": 75, "a": 20, "b": -10, "weight": 1.0}, {"l": 30, "a": -5, "b": 40, "weight": 0.5}]' \
  --codebook-name codebook_4096 --k 5
```

- `--palette-json` — JSON array of Lab colors: `l` 0–100, `a` and `b` −128–127, optional `weight`
  (default `1.0`)
- `--config` (`configs/base.yaml`) — its `distance` section chooses the ranking distance
- `--encoded-documents` (`artifacts/encoded/test_documents.pkl`), `--codebook-name`
  (`codebook_4096`), `--k` (`5`)

### `compress`

Report compression ratio and bits per token for the color path, or compare against gzip and
Product Quantization on raw float32 embeddings.

```bash
tox -e compress -- --embeddings-path embeddings.npy --config configs/base.yaml
tox -e compress -- --embeddings-path embeddings.npy --compare-baselines
```

- `--embeddings-path` (required) — a NumPy `.npy` array of sentence embeddings, one row per
  sentence and `projector.embedding_dim` columns (384 under `configs/base.yaml`). Nothing in the
  repository writes one; save the sentence embeddings of `all-MiniLM-L6-v2` (the model every CLI
  embeds with) with `numpy.save`
- `--compare-baselines` (off) — run gzip (lossless) and Product Quantization (M=48 subspaces,
  k=256 centroids), reporting ratio, bits per token, and reconstruction MSE for each
- `--model-path` (`artifacts/models/projector.pth`), `--mapper-type` (`unconstrained`),
  `--codebook-name` (`codebook_4096`)

Without `--compare-baselines` the analysis quantizes projector outputs against the fixed uniform
Lab grid by nearest-color assignment — a static palette, not a learned vector-quantization
codebook.

---

## Evaluation

### `eval`

Evaluate one dataset and method, for classification or retrieval.

```bash
tox -e eval -- --dataset ag_news --method tfidf
tox -e eval -- --dataset ag_news --method color --task retrieval --k-values 1 5 10 --config configs/agnews_run.yaml --max-samples 4000
tox -e eval -- --dataset newsgroups --method hnsw --k-neighbors 10
```

- `--dataset` (the configured `dataset.name`) — `ag_news`, `imdb`, `newsgroups`
- `--method` (`color`) — `color`, `tfidf`, `hnsw`
- `--task` (`classification`) — or `retrieval`
- `--distance` (the configured `distance.metric`) — any of the [distances](#distances)
- `--k-neighbors` (`5`), `--k-values` (`1 5 10`) — neighbours for k-NN, cut-offs for recall@k and
  NDCG@k
- `--max-samples` (the configured `dataset.max_samples`; `all` for the whole split),
  `--mapper-type` (`unconstrained`),
  `--model-path` (`artifacts/models/projector.pth`), `--codebook-name` (`codebook_4096`)
- `--source` (`dataset`) and the other [authored-corpus flags](#authored-corpus-flags); a
  `--source documents` run reports its dataset as `documents`

Retrieval metrics are label-based: relevance is a shared class label, recall@k is "a same-class
document appears in the top k", and MRR is `1 / rank` of the first same-class hit within the top
max(`--k-values`) results (10 by default), and 0 when there is none. This is the
standard metric-learning Recall@K convention. `tfidf` is classification-only:
`eval --method tfidf --task retrieval` stops with an error, while `eval_suite --task both` skips
its retrieval cells and shows them as n/a. These metrics have floors well above zero: with few
classes a uniformly random ranking already puts a same-class document near the top (recall@5 is
about 0.97 on two-class IMDB). `eval_suite` reports that floor as each dataset's chance row.

### `eval_suite`

Evaluate every (dataset, method, budget) cell and write `reports/eval_results.md`, with one chance
row per dataset: the exact expected scores of uniformly random labels and rankings. Color rows
rank every training document by the chosen histogram distance, and a distance tie goes to the
earlier training document; under the default `wasserstein`, that is exact Earth-Mover distance over
the colors each document uses. Under `sinkhorn` they rank only the training documents whose
histograms are among the max(k, 100) nearest distinct histograms by exact Earth-Mover distance, so
the ranking is approximate. The
`document_color` and `document_code` controls map each whole document to one color, stored as
three float32 or as its palette code, and rank every training document by Euclidean Lab distance,
so their distance column reads `euclidean`. The `hnsw` row ranks the full embedding and reads
`cosine`; `tfidf` is logistic regression and reads `n/a`.
`document_code` and `tfidf` are classification-only. The `bits/doc` column is the size of the
representation each method compares per training document, not the memory of the evaluation index.

```bash
tox -e eval_suite -- --datasets ag_news imdb newsgroups \
  --methods color document_color document_code tfidf hnsw \
  --budgets 4000 4000 4000 --config configs/agnews_full.yaml --mapper-type supervised --task both
```

- `--datasets` (`ag_news imdb newsgroups`), `--methods` (`color document_color document_code tfidf
  hnsw`) — an unknown name is refused when the flags are parsed. The projector and codebook are
  loaded only when `color`, `document_color` or `document_code` runs
- `--config` (`configs/agnews_full.yaml`)
- `--budget` (`4000`) — uniform sample budget; `--budgets` sets one per dataset instead
- `--task` (`classification`) — or `both`, which adds in-suite retrieval metrics and shows the
  classification-only methods' retrieval cells as n/a
- `--distance` (the configured `distance.metric`) — any of the [distances](#distances)
- `--k-values` (`1 5 10`), `--k-neighbors` (`5`)
- `--mapper-type` (`unconstrained`), `--model-path` (`artifacts/models/projector.pth`),
  `--codebook-name` (`codebook_4096`)
- `--output-path` (`reports/eval_results.md`)

### `ablate`

Sweep codebook against distance metric and write the grid to JSON. Wasserstein is
codebook-specific, so a distance calculator is built per cell.

```bash
tox -e ablate -- --dataset ag_news --distance wasserstein jensen_shannon cosine
```

- `--codebooks` (`grid1000=grid:10 learned1000=learned:1000 grid4096=grid:16
  learned4096=learned:4096`) — each spec is `label=grid:<bins per axis>` (a uniform Lab grid:
  `grid:10` has 1,000 colours, `grid:16` has 4,096), `label=learned:<palette size>` (a k-means
  palette) or `label=<artifact name>` (a codebook saved under `artifacts/codebooks/`). The default
  compares a uniform grid with a learned palette at matched 1,000 and 4,096 colours, and needs no
  saved codebook. A learned palette is fitted on the sentence colours of the training draw the
  evaluation uses (`dataset.train_split`, `dataset.max_samples`, `training.seed`), embedded once;
  when it is larger than the distinct training colours, a warning is logged and its spare entries
  repeat colours. A malformed spec, a repeated label, a grid below 2 bins per axis or a missing
  artifact is refused before any text is embedded
- `--distance` (`wasserstein jensen_shannon cosine`) — any of the [distances](#distances);
  `--k-neighbors` (`5`)
- `--dataset` (the configured `dataset.name`), `--model-path` (`artifacts/models/projector.pth`),
  `--mapper-type` (`unconstrained`), `--output-path` (`artifacts/ablations/sweep.json`)

Each row of the table and the JSON gives the codebook, the distance, `bits_per_token`
(`log2` of the palette size), `distinct_colours` (the distinct colours in the palette, which a
learned palette can fall short of), accuracy, macro F1 and the structure correlation.

The default run is slow, because nothing caches the sentence embeddings: every cell re-embeds
its whole training and test draw. On `configs/base.yaml` (12,000 training and 7,600 test AG News
documents) the 12 default cells ran end to end in 1 h 48 min (measured once on a shared 8-core
CPU VM, load average 1 to 14), 5 to 13 minutes a cell. A copy of the config with a smaller
`dataset.max_samples` shortens it: at 200 documents a split the same 12 cells took 94 s.

### `rate_distortion`

Sweep the bit budget to measure a rate–distortion frontier: color-VQ across grid resolutions
(`bins_per_dimension` ∈ {2, 4, 8, 16} → 3/6/9/12 bits), Product Quantization matched to the same
bits, and gzip as one data-dependent point. Records native distortion — ΔE for color-VQ, MSE for
gzip and PQ — and optionally downstream accuracy at each budget.

```bash
tox -e rate_distortion -- --dataset ag_news --budgets 2 4 8 16 --methods color_vq gzip pq \
  --with-accuracy --distance jensen_shannon wasserstein --seeds 42 43 44 --max-samples 1000 \
  --config configs/base.yaml --mapper-type supervised
tox -e rate_distortion -- --source documents --documents-dir documents --split-strategy work \
  --min-paragraph-chars 200 --paragraphs-per-work 60 --validation-fraction 0.2 --test-fraction 0.2 \
  --budgets 2 4 8 16 --methods color_vq gzip pq --with-accuracy --distance jensen_shannon \
  --max-samples 300 --config configs/documents.yaml \
  --model-path artifacts/models/projector_documents_valsel.pth --mapper-type supervised \
  --output-path reports/documents_rate_distortion.md \
  --figure-path reports/figures/documents_rate_distortion.png
```

- `--config` (`configs/base.yaml`) — experiment configuration; its values fill the flags below that
  say "the configured"
- `--model-path` (`artifacts/models/projector.pth`), `--mapper-type` (`unconstrained`) — the
  projector the color-VQ codec and its accuracy are measured with, loaded as the type it was
  trained as
- `--budgets` (`2 4 8 16`) — bins per dimension, not bits
- `--dataset` (the configured `dataset.name`) — `ag_news`, `imdb`, `newsgroups`
- `--methods` (`color_vq gzip pq`), `--with-accuracy` (off), `--distance` (the configured
  `distance.metric` alone; repeatable, any of the [distances](#distances)), `--seeds` (the
  configured `training.seed` alone), `--k-neighbors` (`5`), `--max-samples` (the configured
  `dataset.max_samples`; `all` for the whole split)
- `--output-path` (`reports/rate_distortion.md`), `--figure-path`
  (`reports/figures/rate_distortion.png`)
- `--source` (`dataset`) and the other [authored-corpus flags](#authored-corpus-flags)

Passing more than one `--distance`, or more than one `--seeds`, adds a rate-accuracy diagnosis
section when `--with-accuracy` is also set: the accuracy axis is re-measured under every distance and
seed at a fixed projector, so a
peak that moves with the distance can be told apart from one that belongs to the bit budget. The
first (distance, seed) pair produces the primary tables and the figure; the later sweeps measure the
colour codec alone. A single (distance, seed) cell writes no diagnosis, because one metric cannot
attribute the shape of the curve.

The first command uses the settings `./bin/generate` uses, so it rewrites the committed
`reports/rate_distortion.md` and its figure. The second is `./bin/generate`'s documents stage: it
measures the documents projector over the authored corpus and rewrites the committed
`reports/documents_rate_distortion.md` and its figure.

### `compare_objectives`

Train the projector under each candidate structure objective and score every arm on the held-out
Spearman correlation it is actually judged by, with untrained, linear and unconstrained-head
controls bounding what three dimensions can hold. A pre-registered rule — a margin of more than
2 pooled seed standard deviations on |ρ| plus an accuracy guard — decides whether the committed
projector is replaced.

```bash
tox -e compare_objectives -- --dataset ag_news --arms cosine_centred delta_e_correlation \
  margin_ranking --controls noise pca3 unconstrained_head unconstrained_head_preclamp committed \
  --seeds 42 43 44 45 46 47 48 49 --downstream-top-k 2 --downstream-controls committed --budget 4000 \
  --config configs/agnews_run.yaml
```

- `--arms` (`cosine_centred delta_e_correlation margin_ranking`), `--controls` (`noise pca3
  unconstrained_head unconstrained_head_preclamp committed`), `--seeds` (`42`–`49`) — the
  `committed` control reads the shipped projector off disk and scores it on the same held-out slice
- `--downstream-arms` (empty), `--downstream-top-k` (`2`), `--downstream-controls` (`committed`),
  `--downstream-seeds` (`42 43 44`), `--budget` (`4000`), `--distance` (the configured `distance.metric`),
  `--dataset` (the configured `dataset.name`), `--k-neighbors` (`5`),
  `--k-values` (`1 5 10`) — the nominated arms are the baseline plus the strongest challengers, and every
  listed control is measured downstream too, so the decision can be read against the shipped artifact
- `--train-samples` (the configured `dataset.max_samples`; `all` for the whole split),
  `--selection-samples` (`256`),
  `--structure-samples` (`256`) — the selection and structure slices are disjoint halves of one
  held-out draw from the test split
- `--adoption-threshold-sigma` (`2.0`), `--max-accuracy-drop` (`0.01`), `--model-dir`
  (`artifacts/objectives`), `--codebook-name` (`codebook_4096`), `--committed-model-path`
  (`artifacts/models/projector.pth`)
- `--output-path` (`reports/structure_objective.md`), `--figure-path`
  (`reports/figures/structure_objective.png`)

The command uses the settings `./bin/generate` uses, so it rewrites the committed
`reports/structure_objective.md` and its figure. Without `--config configs/agnews_run.yaml` it falls
back to `configs/base.yaml` and trains on 12,000 samples instead of 400.

### `interpretability`

Score each color axis of the structured mapper on held-out documents and write
`reports/interpretability.md`. Lightness is scored against the IMDB sentiment label
(point-biserial), chroma against the Glasgow concreteness norms (Spearman), and hue against the
gold topics of each topic dataset (adjusted mutual information over 16 hue bins), using a projector
trained by the same recipe on that corpus with `sentiment_source: none`. The shipped projector's
hue is also scored against the IMDB sentiment label, as a diagnostic row.

Every row sits beside the 97.5th percentile of the same statistic over untrained networks of the
same architecture (seeds 0 to `--null-seeds` − 1), a label-free reference (PCA of the training
embeddings read as Lab, in two orders, the stronger kept) and a full-embedding reference (a
logistic or ridge probe on the 384-dim embedding, context only). Intervals are bias-corrected
paired bootstrap intervals. Each claimed row states three facts: above the untrained networks,
beyond the label-free reference, and, for lightness and chroma, specific (the claimed signal is
the strongest of sentiment, Glasgow concreteness and length).

```bash
tox -e interpretability -- --config configs/interpretability.yaml \
  --structured-model artifacts/models/structured_projector.pth \
  --topic-datasets ag_news newsgroups \
  --topic-models artifacts/models/structured_ag_news.pth artifacts/models/structured_newsgroups.pth \
  --concreteness-norms artifacts/lexicons/glasgow_norms.csv --max-samples 4000
```

- `--structured-model` (`artifacts/models/structured_projector.pth`)
- `--topic-datasets` (`ag_news newsgroups`) and `--topic-models`
  (`artifacts/models/structured_ag_news.pth artifacts/models/structured_newsgroups.pth`), one
  model per dataset in the same order. `./bin/generate --only models` trains them with
  `configs/interpretability_ag_news.yaml` and `configs/interpretability_newsgroups.yaml`.
- `--concreteness-norms` (`artifacts/lexicons/glasgow_norms.csv`)
- `--max-samples` (`4000`) test documents per dataset; the training split size and the seed come
  from the config (`dataset.max_samples`, `training.seed`)
- `--null-seeds` (`50`), `--bootstrap-resamples` (`1000`), `--output-path`
  (`reports/interpretability.md`)

The Glasgow Norms (Scott et al., 2019) are not committed. `./bin/generate --only interpretability`
downloads the publisher's supplementary file into `artifacts/lexicons/glasgow_norms.csv` and checks
its SHA-256 before use. To place a copy by hand, download
`https://static-content.springer.com/esm/art%3A10.3758%2Fs13428-018-1099-3/MediaObjects/13428_2018_1099_MOESM2_ESM.csv`
to that path and confirm its SHA-256 is
`30d7776eed9219767f8a6aabdf95d7120cd050ddeab431acef13d435807bbc39`.

### `authorship`

Write `reports/documents_authorship.md` from a held-out evaluation over the authored corpus, using
the trained projector it is given. The colour row ranks every training paragraph by `--distance`, a
distance tie going to the earlier training paragraph; under `sinkhorn` it ranks only the training
paragraphs whose histograms are among the max(k, 100) nearest distinct histograms by exact
Earth-Mover distance, so the ranking is approximate. The controls and `hnsw` are defined as for
`eval_suite`. The multi-seed data-scaling table is read from the committed manifest unless
`--refresh-scaling` re-runs the sweep under `--distance`. The manifest records the distance it was
computed with, and a run whose `--distance` differs from it is refused unless `--refresh-scaling` is
given; the committed manifest was computed with `jensen_shannon`.

```bash
tox -e authorship -- --config configs/documents.yaml \
  --model-path artifacts/models/projector_documents_valsel.pth \
  --codebook-name codebook_documents_valsel --mapper-type supervised --paragraphs-per-work 60
```

- `--config` (`configs/documents.yaml`), `--model-path`
  (`artifacts/models/projector_documents_valsel.pth`), `--codebook-name`
  (`codebook_documents_valsel`), `--mapper-type` (`supervised`)
- `--methods` (`color document_color document_code tfidf hnsw`)
- `--distance` (the configured `distance.metric`, `jensen_shannon` in `configs/documents.yaml`) —
  any of the [distances](#distances); applies to the held-out colour row and the scaling sweep
- `--k-neighbors` (`5`)
- `--refresh-scaling` (off) — re-run the seeds × caps training sweep instead of reading the
  manifest. This is the expensive path; see the benchmark note in the README
- `--scaling-seeds` (`8`), `--scaling-caps` (`60 150 300`), `--scaling-workers` (`1`),
  `--scaling-manifest` (`reports/data/authorship_scaling.json`),
  `--scaling-scratch-dir` (`artifacts/scaling_sweep`)
- `--output-path` (`reports/documents_authorship.md`)
- the [authored-corpus flags](#authored-corpus-flags) but `--source`: it always reads the corpus

---

## Visualization

### `visualize`

Render pipeline figures to `--output-dir`.

```bash
tox -e visualize -- --visualization-type codebook
tox -e visualize -- --visualization-type histograms --dataset ag_news --figure-samples 50
tox -e visualize -- --visualization-type projection --dataset ag_news --figure-samples 200
tox -e visualize -- --visualization-type confusion_matrix --dataset ag_news --method color
```

- `--visualization-type` (`codebook`) — `codebook`, `histograms`, `projection`,
  `confusion_matrix`
- `--dataset` (the configured `dataset.name`), `--method` (`color`), `--k-neighbors` (`5`)
- `--figure-samples` (`500`) — documents drawn from each split the figure uses (the configured
  `dataset.test_split`, and `dataset.train_split` for the confusion matrix), seeded by
  `training.seed`. Histograms and projections skip a document with no sentences
- `--model-path` (`artifacts/models/projector.pth`), `--mapper-type` (`unconstrained`),
  `--codebook-name` (`codebook_4096`), `--output-dir` (`reports/figures`)

### `visualize_corpus`

Compare several labelled text corpora by color: a per-corpus mean color signature and a shared
t-SNE with points colored by corpus. Writes `corpus_color_signatures.png` and
`corpus_color_tsne.png`. Project Gutenberg boilerplate is stripped and paragraphs are sampled
from the body.

```bash
tox -e visualize_corpus -- \
  --corpus-specs "Darwin=data/darwin.txt,Smith=data/smith.txt,Austen=data/austen.txt" \
  --paragraphs-per-corpus 60
```

- `--corpus-specs` (`sample=data/sample_train.txt`) — comma-separated `label=path` pairs
- `--paragraphs-per-corpus` (`60`), `--min-paragraph-chars` (`200`), `--top-colors` (`24`)
- `--model-path` (`artifacts/models/projector.pth`), `--mapper-type` (`unconstrained`),
  `--codebook-name` (`codebook_4096`), `--output-dir` (`reports/figures`)

### `visualize_documents`

Regenerate the authored-corpus figures: the author t-SNE, per-author color signatures, one A4
sheet per book under `reports/figures/a4/<author>__<work>.png`, and the contact-sheet gallery.
Output is deterministic and byte-identical across runs.

```bash
tox -e visualize_documents -- --config configs/documents.yaml \
  --model-path artifacts/models/projector_documents_valsel.pth \
  --codebook-name codebook_documents_valsel
```

- `--figure-split` (`train`) — or `validation`, `test`; `--max-figure-samples` (`2000`),
  `--leading-paragraphs` (`40`)
- `--columns` (`12`), `--top-colors` (`24`), `--dpi` (`150`), `--output-dir` (`reports/figures`)
- `--config` (`configs/documents.yaml`), `--model-path`
  (`artifacts/models/projector_documents_valsel.pth`), `--codebook-name`
  (`codebook_documents_valsel`), `--mapper-type` (`supervised`)
- the [authored-corpus flags](#authored-corpus-flags) but `--source`: it always reads the corpus

### `visualize_lossless`

Tile the lossless barcode pages into a contact sheet and render the semantic-versus-lossless
comparison for one book.

```bash
tox -e visualize_lossless -- --book darwin__origin_of_species
```

- `--book` (`darwin__origin_of_species`) — `<author>__<work>` key, `--title` overrides the caption
- `--lossless-dir` (`reports/figures/lossless`), `--sheets-dir` (`reports/figures/a4`),
  `--columns` (`12`)

---

## Document images

### `encode_image` / `decode_image`

Render one document as a printable A4 "colors of meaning" page — 2480×3508 px at 300 DPI with
embedded DPI metadata — using the genuine `Lab → RGB` of each codebook bin.

```bash
tox -e encode_image -- --text "Markets fell sharply today. Investors fled to bonds." --layout score
tox -e encode_image -- --dataset-path data/sample_test.txt --index 0 --layout signature
tox -e decode_image -- --image-path reports/figures/document_a4.png \
  --encoded-documents artifacts/encoded/test_documents.pkl --k 5
```

- `--layout` (`score`) — `score` is one perceptual cell per sentence in reading order and is
  decodable; `signature` is proportional bands; `mosaic` is a frequency-tinted codebook grid
- `--text` takes precedence over `--dataset-path` (`data/sample_test.txt`) with `--index` (`0`)
- `--model-path` (`artifacts/models/projector.pth`), `--mapper-type` (`unconstrained`),
  `--codebook-name` (`codebook_4096`)
- `--dpi` (`300`), `--output-path` (`reports/figures/document_a4.png`)
- decode: `--image-path`, `--codebook-name`, `--encoded-documents` (none — omit to print only the
  recovered histogram summary), `--k` (`5`), `--config` (`configs/base.yaml`) — its `distance`
  section chooses the distance neighbours are ranked by

Decoding re-samples each cell and re-quantizes it to recover a histogram. Because the codebook
includes out-of-gamut Lab points that `lab_to_rgb` clips, the round-trip is approximate on the
full 4,096-color codebook — enough to retrieve the source document by color distance. A property
test finds it exact on palettes of in-gamut colors (each the Lab value of an 8-bit sRGB color)
more than 2 ΔE apart, except that trailing cells whose color renders as the page's white
(255, 255, 255) cannot be told apart from the blank page and are dropped on decode. The source
text is deliberately not recoverable: the 384→3 projection is lossy by design.

### `encode_lossless` / `decode_lossless`

The lossless counterpart, and a different thing entirely: each cell's color is a data symbol, not
a meaning. `text → UTF-8 → DEFLATE → CRC-framed pages → palette cells → A4 PNG`, with no
embedding, projector, or Lab codebook involved, so no trained artifacts are needed and the exact
bytes come back.

```bash
tox -e encode_lossless -- --text "The exact bytes of this sentence are recoverable."
tox -e encode_lossless -- --input-path reports/austen_pride.txt --output-path reports/figures/austen.png
tox -e decode_lossless -- --input-paths "reports/figures/austen_p*.png" --output-path reports/austen_recovered.txt
```

- `--text` takes precedence over `--input-path`, which is read whole as one document
- `--output-path` (`reports/figures/document_exact.png`) — multi-page runs insert `_p01`, `_p02`
  before the extension
- `--dpi` (`300`), `--cell-size` (`4`) — pixels per module; smaller is denser and less
  print-robust, and must match between encode and decode
- decode: `--input-paths` (`reports/figures/document_exact.png`) takes one path, a comma-separated
  list, or a glob; `--output-path` omitted echoes the text to stdout

A document larger than one page is split across the minimum number of pages. Each page
self-describes its `(page_index, page_count)` and carries a CRC32, so pages decode in any order
and a missing, duplicated, or corrupted page raises rather than returning wrong text. Each page
fills the whole sheet: `--cell-size` fixes the column count and the rows adapt to the content, and
the decoder reads the row count from the page's header row.

---

## Narrative and grounding

### `compass`

Read an ordered story outline — headings or blank lines delimit beats — as a color trajectory.
Each beat's color comes from its whole-text embedding through the structured mapper
(`reports/interpretability.md` records what each axis is shown to carry); each beat is also
rendered as a histogram to measure drift between consecutive beats and coherence against the
whole-book palette. Beats over the
threshold are flagged. Never calls an external service.

```bash
tox -e compass -- --outline outlines/sample_story.md --config configs/structured.yaml \
  --model-path artifacts/models/structured_projector.pth --codebook-name codebook_4096 \
  --mapper-type structured --distance wasserstein
```

- `--outline` (`outlines/sample_story.md`), `--config` (`configs/structured.yaml`) — its `compass`
  section fills the flags below that say so
- `--min-beat-chars` (the configured `compass.min_beat_chars`, `200` in `configs/structured.yaml`)
- `--mapper-type` (`structured`) — the type the projector was trained as: `unconstrained`,
  `structured`, or `supervised`; `--distance` (the configured `distance.metric`) — any
  of the [distances](#distances)
- `--drift-threshold` (the configured `compass.drift_threshold`, `48.2` in
  `configs/structured.yaml`) — metric- and corpus-dependent; the schema's `25.0`, used when a
  config sets none, is uncalibrated
- `--output-path` (the configured `compass.report_path`, `reports/story_compass.md`),
  `--figure-path` (the configured `compass.figure_path`, `reports/figures/story_compass.png`)

A threshold holds only for the metric and outline it was calibrated on. The committed sample's
`48.2` is a demo calibration, not a constant: it is the midpoint between the off-key beat's
coherence and the highest in-topic coherence under the shipped `wasserstein` distance. It lives in
`configs/structured.yaml`'s `compass` section, so the command above needs no threshold flag.
Recalibrate it with the same rule when the distance or the outline changes.

### `grounding`

Audit a retrieval-augmented answer for drift from its retrieved context. The answer and each
passage are encoded as color histograms and the answer's perceptual distance from the uniform
mixture of the passage histograms is measured. The context palette is a mixture of distributions,
never a mean of Lab colors, which would cancel chroma. Never calls an external service.

```bash
tox -e grounding -- --sample samples/rag_grounding.yaml --config configs/base.yaml \
  --model-path artifacts/models/projector.pth --codebook-name codebook_4096 \
  --mapper-type supervised --distance wasserstein --threshold 25
```

- `--sample` (the configured `grounding.sample_path`, `samples/rag_grounding.yaml`) — question,
  retrieved passages, and candidate answers
- `--threshold` (the configured `grounding.threshold`, `25.0`) — metric- and corpus-dependent;
  `25.0` is uncalibrated
- `--mapper-type` (`unconstrained`) — the type the projector was trained as: `unconstrained`,
  `structured`, or `supervised`; the shipped `artifacts/models/projector.pth` is `supervised`
- `--distance` (the configured `distance.metric`) — any of the [distances](#distances)
- `--output-path` (the configured `grounding.report_path`, `reports/grounding_audit.md`)

A large divergence means the answer is topically unsupported by the retrieved passages. A small
one does not certify factual correctness — only that the answer's color distribution lies within
the context's.

### `generate`

Write a book with a language model and audit it with the compass. From a one-paragraph summary
the use case asks the generator for a structured outline, writes each chapter with the preceding
ones in context, and runs the compass over the beats so far after each one. A chapter that drifts
past the threshold is regenerated with a corrective note within the retry budget, and recorded as
a flagged beat if it still drifts.

**Needs Anthropic credentials and is not run in CI.** Sign in with `ant auth login`, or set
`ANTHROPIC_API_KEY`. The development VM and image install `ant` (the `anthropic-cli` Ansible role).
The VM has no browser, so sign in there with `ant auth login --no-browser`: open the URL it prints
on the host, then paste the code back into the terminal. Before it loads the projector, `generate`
checks that a credential is present: an API key, an auth token, an `Authorization` or `X-Api-Key`
header in `ANTHROPIC_CUSTOM_HEADERS`, a sign-in profile, or workload identity federation variables.
With none it stops with one line. It checks presence only, so a sign-in that has expired or been
revoked fails at the first call instead. The unit suite drives the real SDK over a mock HTTP
transport, so every request and every scripted response passes through the SDK's own code, and mypy
checks the adapter's requests against the SDK's published types.

```bash
ant auth login   # or export ANTHROPIC_API_KEY=...
tox -e generate -- --summary "A lighthouse keeper on a fog-bound coast befriends the ghost of a drowned sailor." \
  --num-beats 6 --words-per-beat 500 --tone "sombre, tender" \
  --config configs/structured.yaml --model-path artifacts/models/structured_projector.pth
```

- `--summary`, or `--summary-file` to read it from disk
- `--config` (`configs/structured.yaml`) — its `generation` section fills the flags below that say
  so; its `compass` section is not read
- `--num-beats` (the configured `generation.num_beats`, `8`), `--words-per-beat` (the configured
  `generation.words_per_beat`, `400`), `--tone` (empty)
- `--retry-budget` (the configured `generation.retry_budget`, `2`), `--drift-threshold` (the
  configured `generation.drift_threshold`, `25.0`) — uncalibrated: compass's `48.2` in
  `configs/structured.yaml` is calibrated for the committed outline and does not carry over to
  `generate`
- `--model` (the configured `generation.model`, `claude-opus-4-8`), `--effort` (the configured
  `generation.effort`, `high`) — or `low`, `medium`, `xhigh`, `max`
- `--mapper-type` (`structured`) — the type the projector was trained as: `unconstrained`,
  `structured`, or `supervised`; `--distance` (the configured `distance.metric`) — any
  of the [distances](#distances)
- `--output-dir` (`reports/book`), `--figure-path` (`reports/figures/story_book.png`)

Chapters are written to `reports/book/NN_<title>.md` and the compass audit to
`reports/book/arc.md`. The generator is reached through a provider-agnostic `TextGenerator` port,
so the domain and application layers stay provider-agnostic. The adapter streams both calls: the
outline, planned with structured outputs and numbered by position, and each chapter.

**What is cached.** The outline call carries no cache marker. Each chapter call sends the book
bible (the premise and the outline) as a cached system block, then every chapter written so far as
its own text block, the last of them marked for the cache, then the instruction for the new
chapter. So the call for chapter n + 1 reads the bible and chapters 1 to n - 1 from the cache entry
that chapter n's call wrote. It writes chapter n to the cache for the next call, at 1.25 times the
base input price, and sends only the instruction uncached. In one live run of 3 chapters of 800
words, the chapter calls wrote 1,121, 1,431 and 1,497 tokens to the cache, read 0, 1,121 and 2,552,
and sent 403, 380 and 391 uncached: chapter 3's call read the bible and chapter 1 (1,121 + 1,431)
and wrote chapter 2. A drift rewrite repeats its first attempt byte for byte up to the instruction,
so it reads the whole prefix.

**When caching cannot help.** Each marker caches the whole prefix up to and including its block,
and `claude-opus-4-8` caches no prefix under 1,024 tokens, so the minimum applies to that prefix,
not to the marked block alone. The first chapter's call marks only the bible: if the bible is under
1,024 tokens, that call caches nothing, and the next call caches the bible together with chapter 1
once the two reach 1,024 tokens. In the live run the first chapter's call wrote the 3-beat bible,
1,121 tokens, to the cache. Nor can caching help after the 5-minute cache lifetime, which runs from
the start of the call that last wrote or read the entry: when a chapter and its colour analysis
take longer than that, the next call starts cold and writes its whole prefix again. In the live run
at `high` effort, chapter calls took 28 to 35 seconds, about 50 output tokens a second, so a call
would need about 15,000 output tokens to pass 5 minutes. That can happen at `xhigh` or `max` when a
call uses nearly all of the default 16,000-token cap, or more of a raised one.

**What is counted.** Each call that finishes logs one "Anthropic call finished" event with its
request id, stop reason, duration and four token counts, and `arc.md` adds them up as uncached
input + cache writes + cache reads = input, and output. `input_tokens` is the input neither read
from nor written to the cache. A finished call that fails its stop reason is logged and counted. A
call that raises an HTTP error, loses its connection or gets an error event mid-stream logs no such
event and adds nothing to the totals, although a stream that had started may have been billed for
its input. Where the API gave a request id, it is in the failure instead.

**What fails a call.** A call succeeds only when it stops with `end_turn`. Any other stop reason
fails it: `max_tokens` names the field to raise (`generation.outline_max_tokens` or
`generation.prose_max_tokens`, both 16,000 by default), a refusal says the model's safety
classifier refused, and a response that ends without a stop reason says so. A response with no
text, an outline that does not match its schema, and an outline whose beat count differs from
`--num-beats` fail the same way. Every failure crosses the port as one `GenerationError`, with the
API's explanation and the request id where there is one. The beat count is the use case's own
check, so that failure has no request id: the outline call's id is in its "Anthropic call
finished" event.

**When a call fails.** A failure before any chapter is accepted writes nothing and exits 1 with
"Book generation failed: <reason>. Nothing was written; reports/book still holds any earlier
book." A failure at a later chapter keeps what was paid for: `generate` writes the chapters before
it, `arc.md` marked incomplete and the figure, then exits 1 with "Book generation stopped at
chapter 5 of 8: <reason>. Saved 4 chapters to reports/book." A failed drift rewrite keeps the
chapter's best draft, flagged if it still drifts, logs a warning and the book goes on. Each
failure that ends the run is logged once at ERROR under the run's correlation id, which `arc.md`
also records.

**The output directory.** Before it writes, `generate` removes its own earlier files from the
output directory: `arc.md`, and each regular file named as it names a chapter, which is the
chapter number from `01`, an underscore, the title reduced to lowercase letters, digits and
underscores and cut to 60 characters, and `.md`. Other files and subdirectories stay, and a run
that writes nothing removes nothing. `arc.md` and the summary number chapters from 1, as the file
names do.

**Retries and timeouts.** The SDK retries a call up to 2 times, only before the response starts,
on connection errors, 408, 409, 429 and 5xx, unless the server's `x-should-retry` header says
otherwise. With a sign-in profile or workload identity federation, it also retries a 401 once,
with a fresh token. It allows 5 s to connect and up to 10 minutes for the response headers, then
at most 5 minutes between stream events. A failure after the stream has started is not retried
and fails the call.

---

## Utilities

### `cli`

Runs any command documented above, every section from `train` to `generate`, through one
dispatcher, `colors-of-meaning-cli`, the console script `pyproject.toml` declares. `mutation`,
below, is a tox environment, not a dispatcher command. The first argument names the command: the
module name, which is also its tox environment (`eval`, `eval_suite`, `rate_distortion`, …).
Everything after it is that command's own flags, parsed exactly as `tox -e <command> -- [flags]`
parses them, and its help and errors name `colors-of-meaning-cli <command>`.

```bash
tox -e cli -- --help                                  # list the commands
tox -e cli -- eval --help                             # eval's own flags
tox -e cli -- eval --dataset ag_news --method tfidf   # the same run as tox -e eval -- ...
colors-of-meaning-cli eval_suite --help               # wherever the package is installed
```

`tox -e cli` passes no `ANTHROPIC_*` variable, so `generate` gets no key from the environment
through it. It does pass `HOME`, so an `ant auth login` profile works through it. Only
`tox -e generate` passes `ANTHROPIC_API_KEY` and the other Anthropic credential variables through.
Run `generate` with `tox -e generate -- ...`, or with an installed `colors-of-meaning-cli generate
...` in a shell that holds the credential.

A dispatched command logs as it does under `tox -e <command>`: one `cli_started` event with the
command's name and arguments, then its own events, each written once under one correlation id. No
command, or an unknown one, exits 2 with a usage line that lists every command. The top-level
`--help` loads no command, so it answers without importing torch or numpy.

### `mutation`

Mutation-tests the numeric core with [mutmut](https://github.com/boxed/mutmut) 3. It makes one
small change to the code at a time and re-runs the tests that reach it; a change that no test
notices survives. The scope is the 14 modules listed under `[tool.mutmut]` in `pyproject.toml`:
colour conversion, `LabColor`, the codebook, coloured documents, the lossless payload and cell
geometry, the EMD, Jensen-Shannon and cosine distances, the PQ and colour-VQ baselines, the metrics
calculator, and the palette-query and compression use cases. Logging calls, `raise` messages and
string case changes are left unmutated by configuration. The two architecture test modules are
skipped: every mutated module imports mutmut's trampoline, which the domain and application
allowlists reject, and a test of the source's structure cannot kill a mutant anyway.

It is opt-in: plain `tox` does not run it and neither does any workflow, so it never gates a pull
request. A full run takes about seven minutes with three children; a re-run with nothing changed
re-tests nothing.

```bash
ulimit -c 0
tox -e mutation
MUTMUT_MAX_CHILDREN=8 OMP_NUM_THREADS=1 tox -e mutation
tox -e mutation -- 'colors_of_meaning.shared.lab_utils.*'
```

- `MUTMUT_MAX_CHILDREN` sets how many mutants run at once (3). With many children, set
  `OMP_NUM_THREADS=1` so each child's numerical libraries do not start a thread per core.
- Run `ulimit -c 0` first. A mutant that segfaults, as one Wasserstein mutant does inside POT,
  writes a core dump of over a gigabyte into `build/mutants` on a machine that keeps them.
- Arguments after `--` name the mutants to re-run; glob patterns are allowed.

`mutmut run` exits 0 whatever survives, so the environment never fails on the score. Read the
score from `build/mutants/mutmut-cicd-stats.json` (`killed`, `survived`, `total` and the
timeout, suspicious and segfault counts), which the environment writes after each run; `mutmut
results` then lists the survivors. To see a survivor's diff, run the environment's own mutmut from
the repository root, where it reads `pyproject.toml` to find the mutants:

```bash
/tmp/.tox/mutation/bin/mutmut show colors_of_meaning.shared.lab_utils.x_rgb_to_lab__mutmut_4
```

The mutants and their results live under `build/mutants/`, which git, ruff, semgrep, xenon and
pytest ignore and `tox -e clean` removes.

---

## Not commands

`tox` with no environment runs the quality gates and the test suite. `tox -e format` formats with
ruff, `tox -e watch` re-runs affected tests on change, and `clean`, `build`, and `publish` handle
packaging. `./bin/generate` regenerates every artifact under `reports/` by invoking the
environments above with each report's own committed Reproduce command; `./bin/run-local -c` runs
the API.
