# Colors of Meaning

[![Build Builder](https://github.com/Qualis/colors-of-meaning/actions/workflows/builder.yml/badge.svg)](https://github.com/Qualis/colors-of-meaning/actions/workflows/builder.yml)
[![Build Development](https://github.com/Qualis/colors-of-meaning/actions/workflows/development.yml/badge.svg)](https://github.com/Qualis/colors-of-meaning/actions/workflows/development.yml)
[![Build Service](https://github.com/Qualis/colors-of-meaning/actions/workflows/service.yml/badge.svg)](https://github.com/Qualis/colors-of-meaning/actions/workflows/service.yml)
[![PR Gate](https://github.com/Qualis/colors-of-meaning/actions/workflows/pr-gate.yml/badge.svg)](https://github.com/Qualis/colors-of-meaning/actions/workflows/pr-gate.yml)

**Machine synesthesia for semantic compression and retrieval.** A sentence embedding becomes one
12-bit color, exactly 1024:1 per sentence code, and a document becomes a distribution of colors that
can be classified, searched and printed as an image. What the color code offers is size. In
classification on the tasks measured, with projectors trained on whole texts, one color per document
is not distinguishable from the distribution at the test sizes used, both trail the full embedding,
and no quantizer of the embedding at the same size has been compared.

## What this is

An implementation of the [Colors of Meaning](https://www.qual.is/posts/colors-of-meaning)
experiment. A neural projector maps a 384-dim sentence-transformers embedding to one CIE Lab color,
quantized against a fixed 4,096-color palette. A 384-dim float32 embedding is 12,288 bits; one
palette code is 12 bits — an exact 1024:1 ratio. A document is then a *distribution* over those
colors (a histogram). Evaluation ranks every training document by a histogram distance: exact
Earth-Mover distance over a perceptual Lab ground cost in the main table, Jensen-Shannon for
authorship, and a distance tie goes to the earlier training document. The corpus-search commands
and the API rank the whole corpus too.

```
text → embedding (384-dim) → projector → Lab color → palette code (12-bit) → color histogram
```

The article describes 768-dim embeddings at ~2000:1. This repository ships the 384-dim model, so
the exact ratio here is 1024:1.

## Results

Every number in this section is regenerated from a committed command into a committed report.
Five methods run on each dataset at the same 4,000-document sample budget and seed 42, beside an
exact chance row:

- the **color histogram**, which ranks every training document by exact Earth-Mover distance over
  the colors each document uses;
- two whole-document controls, which map each document's whole text through the same projector
  to **one color** (three float32) or **one code** (its 12-bit palette code) and rank every
  training document by Euclidean Lab distance, the Earth-Mover distance between one-color
  documents;
- **TF-IDF**, a 5,000-term vocabulary feeding logistic regression;
- the **full embedding**, one 384-dim whole-text vector per document, ranked by approximate cosine
  similarity (HNSW).

The rows are in [`reports/eval_results.md`](reports/eval_results.md).

| Dataset | Method | Accuracy | Macro F1 | Bits/doc | MRR | Recall@5 |
|---|---|---|---|---|---|---|
| **AG News** (4-class, 4,000) | Color histogram | 81.85% | 81.86% | 25.1 | 0.84 | 0.93 |
| | One color per document | 81.75% | 81.77% | 96 | 0.84 | 0.93 |
| | One code per document | 81.57% | 81.59% | 12 | — | — |
| | TF-IDF | 86.30% | 86.24% | — | — | — |
| | Full embedding (HNSW) | 88.90% | 88.90% | 12,288 | 0.90 | 0.97 |
| | Chance | 25.00% | — | — | 0.46 | 0.76 |
| **IMDB** (2-class, 4,000) | Color histogram | 53.43% | 53.38% | 180.0 | 0.71 | 0.97 |
| | One color per document | 54.57% | 54.57% | 96 | 0.71 | 0.97 |
| | One code per document | 56.73% | 56.68% | 12 | — | — |
| | TF-IDF | 84.68% | 84.67% | — | — | — |
| | Full embedding (HNSW) | 68.95% | 68.63% | 12,288 | 0.78 | 0.96 |
| | Chance | 50.00% | — | — | 0.69 | 0.97 |
| **20 Newsgroups** (20-class, 4,000) | Color histogram | 19.18% | 18.64% | 235.6 | 0.30 | 0.48 |
| | One color per document | 17.87% | 17.04% | 96 | 0.29 | 0.45 |
| | One code per document | 19.48% | 18.68% | 12 | — | — |
| | TF-IDF | 61.00% | 58.82% | — | — | — |
| | Full embedding (HNSW) | 66.57% | 64.84% | 12,288 | 0.72 | 0.84 |
| | Chance | 5.00% | — | — | 0.13 | 0.23 |

The single-color rows vote differently from the histogram. The histogram votes among its five
nearest. In the single-color rows every training document at or within the
fifth-nearest distance votes, so in the one-code row every document that shares the fifth-nearest
code counts, and a label tie goes to the smaller summed distance.

Per sentence code the compression is exactly 1024:1, but a document is a list of codes. As a code
list the histogram is about 25 bits per AG News document, about 490× smaller than the 12,288-bit
embedding, and about 68× and 52× smaller on the longer IMDB and 20 Newsgroups documents. One code
per document is exactly 1,024× smaller. Color evaluation keeps each training document's dense
4,096-bin histogram, so the saving is not realised in memory.

On AG News the histogram, one color and one code per document are not distinguishable at this
test size, under their different votes: the gaps are at most 0.3 points, against a margin of 1.7.
All three trail TF-IDF by 4.45 to 4.73 points and the full embedding by 7.05 to 7.33.

The histogram's retrieval and one color per document both rank every training document, and the
full embedding is searched by HNSW. All are scored by label: relevance is a
same-class document near the query, the standard metric-learning Recall@K convention, with MRR
truncated at depth 10. The floors are high. A uniformly random ranking scores MRR 0.46 and recall@5
0.76 on AG News, against the histogram's 0.84 and 0.93 and the full embedding's 0.90 and 0.97. On
two-class IMDB recall@5 is uninformative: a random ranking scores 0.9688, above the histogram's
0.9680, one color's 0.9653 and the full embedding's 0.9643. Retrieval does separate the histogram
from one color per document at some cut-offs: on AG News recall@10 is 0.9675 against 0.9550, a gap
of 1.25 points against a margin of 0.86, and on 20 Newsgroups recall@1 is 0.1775 against 0.1585 and
recall@5 0.4780 against 0.4527. TF-IDF and one code per document are classification-only; documents
that share a code tie, so any single ranking of them is arbitrary.

The projector is trained on AG News and applied unchanged elsewhere, so the other two datasets
measure transfer. Topic-trained colors carry little sentiment. On IMDB the histogram reaches 53.43%,
3.43 points above the 50% chance rate against a margin of 1.6. One code per document, with its
different vote, reaches 56.73%, 3.30 points above the histogram against a margin of 2.22; one color
per document is not distinguishable from the histogram at this test size. 20 Newsgroups reaches
19.18%, 3.8× the 5% uniform rate and 3.6× the 5.35% rate of always guessing the most frequent label,
and its three color rows, under their different votes, are not distinguishable from each other at
this test size. On IMDB the full embedding also trails TF-IDF, by 15.7 points, so part of that gap
belongs to the embedding rather than the color bottleneck. Per-dataset retraining is not done.

**What the controls can and cannot show.** The projector was trained with labels on whole-text
embeddings, so the single-color controls give it its training input, while the histogram feeds it
one sentence at a time. That may favor the controls. The whole-text rows, in turn, see at most
256 word-pieces of a document, while the histogram sees every sentence, and that may favor the
histogram. Neither effect is measured here, and no quantizer of the embedding at the same size,
such as a 4,096-centroid k-means code, has been compared.

**How much structure survives.** On a held-out slice the Spearman correlation between embedding
cosine similarity and color distance is ρ = −0.3811 for the shipped projector
([`reports/structure_objective.md`](reports/structure_objective.md)). It is negative by design —
closer meanings map to closer colors — and −1 would be perfect preservation, so |ρ| ≈ 0.38 is
weak-to-moderate neighborhood preservation: real structure survives the projection to Lab, and a
meaningful share is lost.

**What that share is lost to.** The projector was scored on ρ but never trained on it, so the
residual could never be attributed. Training the same architecture on the metric it is judged by
moves ρ to −0.5196 ± 0.0024 over 8 seeds, against −0.4182 ± 0.0156 for today's objective — while an
untrained projector floors at −0.0781 and an untrained PCA-3 already reaches −0.3263. Removing the
Lab gamut head does not help (−0.3833 clamped, −0.4135 pre-clamp), so most of the gap belonged to
the objective rather than to three dimensions. The shipped projector is nevertheless unchanged: it
is trained by the supervised mapper, and on the same held-out slice at the matched 4,000 budget it
scores 0.8156 against the better-correlated arm's 0.7390 — ρ and task accuracy do not move
together across mapper families. The pre-registered rule, the seed error bars and both controls
are in [`reports/structure_objective.md`](reports/structure_objective.md).

### Authorship on real prose

A Project Gutenberg corpus of 22 authors and 133 works is a first-class dataset source: the
parent directory is the label, and whole works are held out per author, so accuracy measures
generalization to unseen books rather than memorization of one. A projector trained and
validation-selected on it reaches **11.0%** held-out 22-way authorship accuracy, 2.4× the 4.5%
chance rate. That row ranks every training paragraph by Jensen-Shannon distance. TF-IDF, a
5,000-term vocabulary feeding logistic regression, reaches 37.2%, and the full 384-dim embedding
24.7%. One color per paragraph reaches 12.2% and one code per paragraph 14.7%. Their differences
from the histogram are within the noise of a 22-work test set, and the single-color rows vote
differently: every paragraph at or within the fifth-nearest distance votes.

Of the 26.2-point gap to TF-IDF, 13.7 points lie between the full embedding and the color
histogram for the shipped documents projector. It was trained at a cap of 300 paragraphs per work
on whole-paragraph embeddings, its checkpoint was selected noisily on the validation accuracy of
one code per paragraph, and every reference paragraph was in its training set. Whether that split
is a general cost of 12-bit color has not been measured, and it is not only this checkpoint's: on
the same references and test set, the scaling sweep's eight checkpoints trained at the same
300-paragraph cap average 0.185 for the histogram, 6.2 points below the full embedding. The rest
of the gap to TF-IDF is the embedding model and the classifier: MiniLM against TF-IDF, and a
nearest-neighbour vote against a trained logistic regression.

The scaling sweep scores only the color histogram row, under the run's distance (Jensen-Shannon
for the committed manifest), and more training data helps it. Over 8 seeds, raising the
paragraphs-per-work cap moves accuracy from 0.131 at 60 to 0.147 at 150 and 0.185 at 300 (+0.054
overall, 1.41×), with most of the gain between 150 and 300 —
[`reports/documents_authorship.md`](reports/documents_authorship.md).

### Rate–distortion

![Rate-distortion frontier](reports/figures/rate_distortion.png)

The 1024:1 headline is one operating point. Sweeping the bit budget turns it into a measured
frontier against gzip and Product Quantization at matched budgets. Color-VQ's mean ΔE falls from
116.7 at 3 bits to 6.8 at 12 bits, while gzip stays lossless at ~11,400 bits/token. Under exact
Earth-Mover distance over 3 seeds, downstream accuracy rises with the budget up to 9 bits, 0.7990,
and is 0.7997 at 12. Jensen-Shannon is the exception — it peaks at 9 bits (0.7820) and falls to
0.7360 at 12 — because at 4,096 bins a 1-3 sentence item is a ~3-hot histogram and JS saturates
on disjoint supports. The earlier reading of that drop as a cost of the bit budget was a metric
artifact — [`reports/rate_distortion.md`](reports/rate_distortion.md). The figure plots only the
first sweep, Jensen-Shannon at seed 42, so its accuracy line peaks at 9 bits; the 3-seed means
quoted here are in the report's rate-accuracy diagnosis table.

```bash
tox -e rate_distortion -- --dataset ag_news --budgets 2 4 8 16 --methods color_vq gzip pq --with-accuracy --distance jensen_shannon wasserstein --seeds 42 43 44 --max-samples 1000 --config configs/base.yaml --mapper-type supervised
```

### Interpretable axes

The structured mapper is trained toward unsupervised semantic clusters (hue), the sentiment label
(lightness) and a placeholder concreteness list (chroma). Each axis is scored on 4,000 held-out
documents: lightness against the IMDB sentiment label it was trained toward, chroma against the
published Glasgow concreteness norms (Scott et al., 2019) instead of the placeholder, and hue
against the gold topics of AG News and 20 Newsgroups, which it never sees. Beside each score sit
the 97.5th percentile of 50 untrained networks, a label-free PCA projection of the embedding, and
what the full embedding holds about the same signal. Intervals are 95% paired bootstrap
intervals.

| Axis ↔ signal | Score [95% CI] | Above untrained | Beyond label-free | Specific |
|---|---|---|---|---|
| lightness ↔ IMDB sentiment (point-biserial) | 0.600 [0.581, 0.619] | yes | yes | yes |
| chroma ↔ Glasgow concreteness (Spearman) | 0.157 [0.126, 0.187] | yes | yes | no |
| hue ↔ AG News topic (AMI) | 0.308 [0.297, 0.321] | yes | no | n/a |
| hue ↔ 20 Newsgroups topic (AMI) | 0.184 [0.176, 0.192] | yes | no | n/a |

- Lightness tracks sentiment, beyond the untrained networks and the label-free reference, and
  specifically.
- Chroma carries a weak concreteness signal, above untrained networks and the label-free
  reference, but it tracks the sentiment label (−0.357) and review length (+0.245) more strongly,
  and it barely varies: SD 1.2 on a 0–128 scale.
- Hue carries topic when the mapper is trained on the corpus, but less than the angle of the
  embedding's top two principal components (0.355 on AG News, 0.255 on 20 Newsgroups). On the
  shipped IMDB projector it carries the sentiment label (AMI 0.149 against 0.012 for
  untrained networks).

[`reports/interpretability.md`](reports/interpretability.md) gives the method, every reference and
the specificity table. `./bin/generate --only interpretability` downloads and checksums the norms
and trains the two topic projectors when they are absent.

```bash
tox -e interpretability -- --config configs/interpretability.yaml --structured-model artifacts/models/structured_projector.pth --topic-datasets ag_news newsgroups --topic-models artifacts/models/structured_ag_news.pth artifacts/models/structured_newsgroups.pth --concreteness-norms artifacts/lexicons/glasgow_norms.csv --max-samples 4000 --null-seeds 50 --bootstrap-resamples 1000
```

### Measured against the article

| The article proposed | Where this landed |
|---|---|
| Full pipeline: Lab mapping → 4,096-color palette → color-histogram documents → Wasserstein retrieval, with topic, sentiment, and search tasks | Shipped. Evaluation ranks every training document by the histogram distance, and the corpus-search commands rank the whole corpus by it |
| Interpretable hue / lightness / chroma axes | Partial: lightness tracks sentiment; hue carries topic when trained on the corpus, and less than an untrained PCA projection; chroma carries a weak, non-specific concreteness signal |
| ~2,000:1 compression, assuming 768-dim embeddings | Partial: an exact 1024:1 per sentence code at the shipped 384-dim model, about 490× per AG News document as a code list |
| "Competitive accuracy with dramatically less space" | Partial: the representation is smaller, but color evaluation keeps dense histograms, so the saving is not realised in memory; in classification every color row trails TF-IDF and the full embedding, and one color per document is not distinguishable from the histogram at the test sizes used |
| Lossless storage (the article is lossy-only) | Beyond the article: a byte-exact A4 color-barcode codec |
| Other perceptual modalities (sound, touch, taste) | Future work |

## Limitations

- In classification every color row, the histogram and both single-color controls, trails TF-IDF and
  the full embedding on every dataset measured here. The compression per sentence code is exact, but
  no quantizer of the embedding at the same size has been compared, so whether color is a good use
  of those bits is untested.
- The authorship color rows depend on one documents-projector checkpoint, selected noisily on the
  validation accuracy of one code per paragraph. Retraining it is a recorded follow-up.
- Structure preservation is not a proxy for task accuracy, and the shipped projector is
  deliberately not the best-correlated one available. The strongest objective measured reaches
  ρ = −0.5196 but scores 0.7390 on AG News at the matched 4,000 budget; the shipped projector sits
  at ρ = −0.3811 and scores 0.8156. A pre-registered rule decided which one ships, and
  [`reports/structure_objective.md`](reports/structure_objective.md) records it either way.
- The committed projector is trained on AG News. It transfers weakly to sentiment and modestly to
  20-class topic.
- The `documents/` corpus is git-ignored, so authorship results, per-book figures, and
  documents-sourced sweeps are local opt-in runs. The AG News results are the CI-reproducible
  ones.
- Book generation needs Anthropic credentials and a non-deterministic model, so it is the one
  artifact here with no reproducible command.
- The grounding audit is a distributional off-context signal, not a factuality or citation
  checker. A small divergence says an answer's colors sit inside its retrieved context, not that
  the answer is correct.
- The A4 semantic sheet round-trips only approximately on the full 4,096-color palette, because
  the palette includes out-of-gamut Lab points that `lab_to_rgb` clips. A property test finds the
  score layout exact on palettes of in-gamut colors (each the Lab value of an 8-bit sRGB color)
  more than 2 ΔE apart, except at the end of a score: trailing cells whose color renders as the
  page's white (255, 255, 255) cannot be told apart from the blank page and are dropped on decode.

## Gallery

A seeded sample of training paragraphs, each encoded to a color distribution, projected to 2-D with
t-SNE and colored by author from a ten-color palette, so with 22 authors several share a color.
t-SNE keeps local neighborhoods, not the distances between groups, so the picture shows the encoding
rather than author clusters. Below it, every book becomes an A4 color signature — one cell per book,
ordered by author:

![t-SNE of document color distributions, colored by author](reports/figures/documents_color_tsne.png)

![Contact sheet of the A4 color signature for each of the 133 works](reports/figures/documents_a4_gallery.png)

The same book, colored two ways: its meaning at 12 bits per sentence, and its exact bytes.

![On the Origin of Species rendered as a lossy semantic signature beside its lossless color barcode](reports/figures/documents_two_ways.png)

The right-hand page decodes. Download the one below and recover the full text of *A Christmas
Carol*, byte-for-byte:

```bash
tox -e decode_lossless -- --input-paths reports/figures/lossless_a_christmas_carol.png
```

![A Christmas Carol stored losslessly as a single A4 color barcode](reports/figures/lossless_a_christmas_carol.png)

All 133 works round-trip with zero failures in a local run; the CI-reproducible proof is this
committed page and the codec's round-trip test suite. Every per-book sheet and barcode page is in
the [image gallery on Google Drive](https://drive.google.com/drive/folders/1kfENTLEe_Zaw6Q4kcgwTYXuDQwNAo9ap).

## Pipeline

Processes in blue, artifacts in green — a lossy semantic path at 1024:1 per sentence code, and a
separate model-free lossless codec:

```mermaid
flowchart TD
    classDef proc fill:#dbeafe,stroke:#1d4ed8,color:#1e3a8a;
    classDef art fill:#dcfce7,stroke:#15803d,color:#14532d;

    HF["HF datasets<br/>AG News · IMDB · 20 Newsgroups"]
    DOCS["Document corpus<br/>documents/{author}/{work}.txt"]

    HF --> TRAIN(["train"])
    DOCS --> TRAIN
    TRAIN --> MODEL["projector.pth"]
    TRAIN --> CB["codebook.pkl · 4,096 colors"]

    subgraph ENCODE["Semantic encoding — lossy, 1024:1 per sentence code"]
        EMB["384-dim embedding"] --> PROJ["projector → CIE Lab"] --> QZ["quantize → 12-bit color"] --> HIST["color histogram<br/>document = color distribution"]
    end
    HF --> EMB
    DOCS --> EMB
    MODEL -. loads .-> PROJ
    CB -. loads .-> QZ

    HIST --> EVAL(["eval · eval_suite<br/>rate_distortion · interpretability"])
    HIST --> VIS(["visualize_documents · encode_image"])
    HIST --> QRY(["query · compass · grounding"])
    EVAL --> A1["committed reports<br/>under reports/"]
    VIS --> A2["t-SNE, signatures,<br/>per-book A4 sheets"]
    QRY --> A3["ranked documents,<br/>story arcs, verdicts"]

    subgraph LOSSLESS["Lossless codec — model-free, byte-exact"]
        ELL(["encode_lossless"]) --> BAR["A4 color-barcode page(s)"] --> DLL(["decode_lossless"]) --> EXACT["exact source text"]
    end
    DOCS --> ELL

    class TRAIN,EVAL,VIS,QRY,ELL,DLL proc;
    class MODEL,CB,HIST,A1,A2,A3,BAR,EXACT art;
```

`train` produces the projector and the codebook; the encoder loads both to turn any document into
a color histogram, and the downstream commands turn that histogram into reports, figures, and A4
sheets. The lossless codec shares none of it: `text → DEFLATE → color-barcode pages` needs no
trained artifacts at all.

## Quick start

```bash
colima start --cpu 2 --memory 2 --vm-type=vz --mount-type=virtiofs --dns 8.8.8.8
vagrant up && vagrant ssh
tox                    # every quality gate, the test suite, 100% coverage
```

From there, [Reproducing the results](#reproducing-the-results) regenerates the tables above, and
the section below is what else the pipeline does. The baselines need no trained artifacts:
`tox -e eval -- --dataset ag_news --method tfidf`.

## What you can do with it

Every command below has its full flag list in [`docs/cli.md`](docs/cli.md). All but the three
lossless commands read an experiment config, the YAML their `--config` names, and a flag that sets
a config value, such as `--dataset`, `--distance` or `--max-samples`, follows one rule: an explicit
flag wins, otherwise the YAML decides, otherwise the schema default. `--help` marks such a flag
`(default: from --config)` ([Config and flags](docs/cli.md#config-and-flags)). One vocabulary names
every color-histogram distance: `wasserstein` (exact Earth-Mover), `sinkhorn` (entropic),
`jensen_shannon` and `cosine`. Every command also runs as `colors-of-meaning-cli <command> [flags]`.

**Query by color palette.** Retrieve documents by naming Lab colors and weights, from the CLI or
`POST /query/palette`.

```bash
tox -e query -- --palette-json '[{"l": 75, "a": 20, "b": -10, "weight": 1.0}]' --k 5
```

**Render a document as an A4 sheet.** One printable page of a document's color distribution at
true A4 size (2480×3508 px at 300 DPI, DPI metadata embedded). The `score` layout is decodable:
re-reading the page recovers a histogram close enough to retrieve the source document. The source
*text* is not recoverable — the 384→3 projection is lossy by design.

```bash
tox -e encode_image -- --text "Markets fell sharply today." --layout score
tox -e decode_image -- --image-path reports/figures/document_a4.png --encoded-documents artifacts/encoded/test_documents.pkl
```

**Store a document losslessly.** A model-free color barcode: `text → UTF-8 → DEFLATE →
CRC-framed pages → A4 PNG`. No embedding, projector, or palette is involved, so it needs no
trained artifacts and returns the exact bytes. Long documents split across the minimum number of
pages, each self-describing its index and count, so pages decode in any order and a missing or
corrupt page raises rather than returning wrong text. Losslessness holds for the digital
round-trip; print-and-scan robustness is out of scope.

```bash
tox -e encode_lossless -- --input-path reports/austen_pride.txt
tox -e decode_lossless -- --input-paths "reports/figures/austen_p*.png"
```

**Compare corpora by color.** Per-corpus color signatures and a shared t-SNE for several labelled
text corpora.

```bash
tox -e visualize_corpus -- --corpus-specs "Darwin=data/darwin.txt,Austen=data/austen.txt"
```

**Read a story as a color trajectory.** The narrative compass reads each beat of an ordered
outline as a color, taken from the beat's whole-text embedding through the structured mapper;
[`reports/interpretability.md`](reports/interpretability.md) records what each axis is shown to
carry. Each beat is also a histogram, giving drift between consecutive beats and coherence against
the whole-book palette. The committed sample is a seven-chapter seafaring arc with a *Quarterly
Earnings Review* dropped into it, and the compass isolates that beat: hue 16° where every
narrative chapter sits between 185° and 201°, the lowest lightness, and the largest distance from
the book's palette. On this projector hue moves with lightness, so the two are not independent
evidence. The drift threshold, 48.2, is calibrated for this outline under the `wasserstein`
distance and set in `configs/structured.yaml`, so the command needs no threshold flag.

![Narrative color compass](reports/figures/story_compass.png)

```bash
tox -e compass -- --outline outlines/sample_story.md --config configs/structured.yaml --model-path artifacts/models/structured_projector.pth --mapper-type structured --distance wasserstein
```

**Audit RAG grounding.** Encode an answer and its retrieved passages as color histograms and
measure the answer's distance from the passage mixture — a cheap off-context signal. On the
committed sample, a grounded answer scores 13.35 and an off-context answer about interest rates
scores 85.62, against a threshold of 25.

```bash
tox -e grounding -- --sample samples/rag_grounding.yaml --config configs/base.yaml --mapper-type supervised --distance wasserstein --threshold 25
```

**Write a book and audit it.** The projector is a lossy encoder that never runs in reverse, so it
cannot write. `generate` pairs Claude — behind a provider-agnostic `TextGenerator` port — with
the compass: the model plans an outline and writes each chapter with the preceding ones in
context, while the compass audits the color arc after every beat. A chapter that drifts past the
threshold is rewritten with a corrective note, up to a bounded retry budget, and flagged if it
still drifts. In one run, `claude-opus-4-8` wrote six ~520-word chapters (~16.1k uncached input
tokens and 7.2k output tokens; that run predates cache accounting, so any cache writes and reads
went unrecorded) with zero regenerations and zero flags, lightness and hue dipping through the
flashback and the crisis and recovering at the finale.
Needs Anthropic credentials (`ant auth login`, or `ANTHROPIC_API_KEY`); not run in CI.

```bash
ant auth login   # or export ANTHROPIC_API_KEY=...
tox -e generate -- --summary "A lighthouse keeper befriends the ghost of a drowned sailor." --num-beats 6 --words-per-beat 500
```

**Run it on your own prose.** Drop UTF-8 files under `documents/<author>/<work>.txt`. The parent
directory names the author and becomes the label, Project Gutenberg boilerplate is stripped, and
paragraphs become samples. Whole works are held out per author into train / validation / test
(0.2 / 0.2 by default, so roughly 60/20/20). Authors with fewer than three works fall back to a
paragraph-level split, and authors yielding fewer than three qualifying paragraphs are skipped.
The first command is `./bin/generate`'s documents rate-distortion stage: it measures the documents
projector and rewrites
[`reports/documents_rate_distortion.md`](reports/documents_rate_distortion.md) and its figure.

```bash
tox -e rate_distortion -- --source documents --documents-dir documents --split-strategy work --min-paragraph-chars 200 --paragraphs-per-work 60 --validation-fraction 0.2 --test-fraction 0.2 --budgets 2 4 8 16 --methods color_vq gzip pq --with-accuracy --distance jensen_shannon --max-samples 300 --config configs/documents.yaml --model-path artifacts/models/projector_documents_valsel.pth --mapper-type supervised --output-path reports/documents_rate_distortion.md --figure-path reports/figures/documents_rate_distortion.png
tox -e authorship -- --config configs/documents.yaml --mapper-type supervised --paragraphs-per-work 60
```

## Reproducing the results

The shipped projector is trained from [`configs/agnews_run.yaml`](configs/agnews_run.yaml), which
pins `training.seed: 42`, `training.device: cpu`, `dataset.max_samples: 400`, the 4,096-color
codebook, and exact perceptual Lab EMD. That 400-sample cap is the training-set size of
`projector.pth`. Under this config it is also the default sample cap of `eval` when
`--max-samples` is omitted, and of the training split of `compare_objectives` when
`--train-samples` is omitted.

```bash
tox -e train -- --config configs/agnews_run.yaml --mapper-type supervised
```

Training prints `Structure-preservation correlation: -0.3904`. That figure is in-sample: the best
epoch's score on 256 of the projector's own training embeddings, the same slice that selected that
epoch. The held-out figure quoted above, −0.3811, comes from
[`reports/structure_objective.md`](reports/structure_objective.md).

The multi-dataset table at the top of this file comes from one command:

```bash
tox -e eval_suite -- --datasets ag_news imdb newsgroups --methods color document_color document_code tfidf hnsw --budgets 4000 4000 4000 --config configs/agnews_full.yaml --mapper-type supervised --task both
```

Trained artifacts land under `artifacts/` and are git-ignored: `models/projector.pth`,
`codebooks/codebook_4096.pkl`, `encoded/test_documents.pkl`.

**Tolerance.** Training honours `training.seed`, so on the reference environment — CPU, PyTorch
2.x, the locked dependency set — re-running regenerates bit-identical weights and therefore the
exact numbers above; the evaluation is deterministic given those weights. Across different
hardware or library versions expect up to ±1 point on accuracy and ±0.02 on the correlation,
which `--deterministic` tightens further.

Everything under `reports/` regenerates from a committed command: `./bin/generate` runs each
report's own Reproduce command (`--list`, `--dry-run`, `--only <stage>`). The 24-training
authorship sweep is the exception in cost — a vectorised selection pass took it from a projected
626 h to a projected 7 h at one worker
([measurements](.specs/038-authorship-sweep-performance/BENCHMARK.md)). Measured, a full refresh
took about 11 h at one worker and 4 h 10 min at `--scaling-workers 4`, so the report reads from a
committed manifest unless `--refresh-scaling` is passed.

## Development

Tested with `vagrant` 2.4.3, `ansible` 2.18.3, `colima` 0.8.1, and `docker` 28.0.2. Dependencies
are managed with `uv`; `pyproject.toml` and `uv.lock` are both committed, and `tox` installs from
the lock.

| Command | What it does |
|---|---|
| `tox` | Every quality gate, the full test suite, 100% coverage |
| `tox -e format` | Format with ruff |
| `tox -e watch` | Re-run affected tests on change |
| `tox -e mutation` | Mutation-test the numeric core with mutmut; opt-in, never part of the gate ([how to run and read it](docs/cli.md#mutation)) |
| `./bin/run-local -c` | Run the API locally |
| `./bin/smoke-service <image> [version]` | Start a service image and check it is live, non-root, echoes and logs a request's correlation ID, stops cleanly and, given a version, reports it in `/openapi.json` |
| `./bin/generate` | Regenerate every artifact under `reports/` |
| `tox -e cli -- <command> [flags]` | Run any CLI command but `generate` through the `colors-of-meaning-cli` dispatcher; `<command>` is its tox environment name, and `tox -e cli -- --help` lists them. Under tox, run `generate` with `tox -e generate`, the only environment that passes the Anthropic credential variables; `tox -e cli` passes `HOME`, so only an `ant auth login` profile reaches `generate` through it ([details](docs/cli.md#cli)) |

Every science and visualization command is in [`docs/cli.md`](docs/cli.md), with the config rule
(an explicit flag wins over the YAML, which wins over the schema default) and the distance
vocabulary. Shell scripts are checked with `shellcheck -x ./*.sh bin/*` and playbooks with
`ansible-lint -p infrastructure/ansible/playbook-*.yml`.

The quality gates are ruff check, ruff format, bandit, semgrep, radon, xenon, mypy, and
pip-audit, all passing, with 100% test coverage enforced. Use `tox` rather than `pytest` directly
— `pytest` alone skips eight of those gates.

### API access

The API is unauthenticated. Every endpoint is open, so run it locally or on a trusted network.
It is a research service for exploring the color pipeline, not a multi-tenant one.

### Service image

`./build-service.sh [amd64|arm64]` builds the API image with Packer and Ansible and tags it
`svanosselaer/colors-of-meaning-service:<version>-<arch>`. With no argument it builds both
architectures, the foreign one under emulation, which needs QEMU registered with the Docker host.
Runtime dependencies are installed from `uv.lock` with `pip --require-hashes` into a root-owned
virtual environment, and the API runs as the unprivileged `runner` user (uid 1000) from
`/home/runner` on port 8000.

CI builds each architecture natively, amd64 on `ubuntu-latest` and arm64 on `ubuntu-24.04-arm`,
and runs `./bin/smoke-service <image> <version>` on each image before it is pushed: the image
must report the build's version in `GET /openapi.json`, answer `GET /health/live` with
`{"status":"up"}`, answer `GET /health/ready` with 503 (the image carries
no artifacts), echo the `X-Correlation-ID` sent with it and log that ID in the JSON line its
unhealthy-readiness warning writes, run PID 1 as non-root, start without the
uvicorn reloader, and exit cleanly on `docker stop`.

Every image push waits for the whole test suite, which runs once per workflow run before either
architecture is built. What a run publishes depends on why it ran, and `bin/release-channel`
decides it:

| Run | Images and multi-arch manifest lists | Moving tag | GitHub |
|---|---|---|---|
| a push to `main` | `<version>-amd64`, `<version>-arm64` and the `<version>` list, for a development version such as `0.1.0.post1.dev3.g1a2b3c4` | `main` | nothing |
| an annotated tag `vX.Y.Z` on `main`'s first-parent line | `X.Y.Z-amd64`, `X.Y.Z-arm64` and the `X.Y.Z` list | `latest`, unless a higher release exists | a release with the wheel and the sdist |
| an annotated tag `vX.Y.Z-rc.N` on `main`'s first-parent line | `X.Y.ZrcN-amd64`, `X.Y.ZrcN-arm64` and the `X.Y.ZrcN` list | none | a pre-release with the wheel and the sdist |
| a schedule, a manual run or a re-run | nothing | none | nothing, except that re-running a failed `release` job creates its release |

From the first release on, `latest` is always the newest release, and `main` is the newest build
of the `main` branch. The image is the release artifact. The wheel and the sdist are attached for
provenance: their metadata lists the project's unpinned requirements, so a reproducible install
is the source at the tag plus `uv sync --locked`. CI pushes a version's tags once. A re-run
pushes no image, even when it turns green, so a release tag whose run failed is left as it is and
the next version is tagged instead, unless only its `release` job failed: re-running that job
creates the GitHub release for the images the first attempt pushed. A `main` build whose
publishing failed stays unpublished until the next merge. A base-image or dependency fix reaches
users in a new patch release. Docker Hub tags stay writable to anyone who holds the Docker token.

`artifacts/` is not part of the image, so
`GET /health/ready` answers 503 until the codebook and projector exist under
`/home/runner/artifacts/`, and `POST /query/palette` answers 503 unless the encoded corpus is
there when the container starts. The default experiment config ships inside the package; set
`APP_EXPERIMENT_CONFIG` to use another. The API checks the whole file when it starts: a file it
cannot read, or an invalid value in any section, stops it after one `experiment_config_invalid`
log line that names the file. Beyond that check it uses two sections. The `distance` section
picks the query distance. In the `codebook` section, `bins_per_dimension` sizes the uniform grid
the API falls back to when the codebook artifact is absent, and a loaded codebook whose size
differs from `num_bins` is still served, with a `codebook_size_mismatch` warning. The model,
codebook and corpus paths do not come from it.

## Architecture

Hexagonal architecture (ports and adapters) with domain-driven design, enforced by `pytest-archon`
tests rather than convention:

- **Domain** — entities, repository and service interfaces as ABCs. No frameworks, no I/O.
- **Application** — use cases that orchestrate domain services, with dependencies injected.
- **Infrastructure** — adapters implementing the domain ports: ML mappers and distance
  calculators, dataset adapters, classifiers and retrievers, visualization, persistence,
  health.
- **Interface** — FastAPI controllers with Pydantic DTOs, and `tyro` CLIs.
- **Shared** — configuration and Lab color utilities.

Layer inventory, design rationale, and the evaluation strategy are in
[`docs/design.md`](docs/design.md). The full command reference is [`docs/cli.md`](docs/cli.md).
The coding standards and architectural rules the suite enforces are in
[`.claude/CLAUDE.md`](.claude/CLAUDE.md), and the development skills that support them are in
[`.claude/skills/`](.claude/skills/README.md).

Use cases receive their collaborators through their constructors; a
[Lagom](https://github.com/meadsteve/lagom) container composes the API, and each CLI wires its own
adapters at its entry point. The application logs JSON lines on stderr, and every record carries a
correlation ID: one per CLI run, and one per HTTP request, taken from a valid `X-Correlation-ID`
request header or generated, and echoed in the response (except on an unhandled-error 500).
uvicorn's own server and access lines, and other libraries' output such as progress bars, keep
their own format. The API's declared responses are
pinned by a committed OpenAPI snapshot test, and mypy checks the Anthropic adapter's requests
against the SDK's published types. The builder, development and service images are built natively
on amd64 and arm64 runners with Packer and Ansible and published as multi-arch manifest lists.

## Contributing

1. Read [`.claude/CLAUDE.md`](.claude/CLAUDE.md) for the coding standards and architectural rules.
2. Keep coverage at 100% and respect the layer boundaries.
3. One logical assertion per test, named `test_should_<behaviour>`, adding `_when_<condition>`
   where a condition distinguishes the case.
4. Run `tox -e format`, then `tox`, before committing.
