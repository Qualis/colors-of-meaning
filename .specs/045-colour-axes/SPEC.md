# Feature: Test the colour axes against independent signals

## Overview

The README says the structured mapper's three axes are interpretable and "VALIDATED": hue tracks
topic, lightness tracks sentiment, and chroma tracks concreteness, each clearing a negative
control on held-out data (hue↔topic NMI 0.129, lightness↔sentiment 0.572, chroma↔concreteness
0.331). The 2026-12-14 review (finding 5) found that only lightness↔sentiment stands. Its fix #4
is: "Re-test the colour axes against an independent topic label with a real lexicon, or downgrade
the claim."

This spec's investigation reproduced the committed report exactly (all six scores to four
decimals) and then measured what each number means:

1. **"Hue↔topic" is scored against the sentiment label.** The use case passes the same IMDB label
   as both `topics` and `sentiments` (`evaluate_interpretability_use_case.py:57–61`), and the CLI
   accepts only `--dataset imdb`. On IMDB, hue is a second sentiment readout: the hue bin explains
   91% of the variance of lightness ranks, and conditioning on lightness removes 95% of hue's
   information about the label (VERIFIED). The cause is the loss: hue's angular term (at most 2)
   is summed at equal weight with lightness and chroma squared errors of about 700–1,100 Lab
   units², so the shared backbone is shaped by the other two heads and hue never fits its own
   cluster targets (VERIFIED).
2. **Hue on real topic labels.** Structured projectors trained by the shipped recipe on AG News and
   on 20 Newsgroups carry topic: AMI 0.308 and 0.184 on 4,000 held-out documents, far above
   untrained networks. But the angle of the embedding's top two principal components, which uses
   no training at all, carries more: 0.355 and 0.255 (VERIFIED). The shipped IMDB projector applied
   to either corpus scores AMI 0.056: above untrained networks, far below the corpus-trained
   projectors (VERIFIED).
3. **The "Brysbaert" lexicon is a hand-written placeholder.** It has 65 words: 40 concrete
   (4.55–4.97) and 25 abstract (1.48–1.85), none between. Only 3 of the 65 values match the
   published Brysbaert et al. (2014) norms to two decimals. Spec 008 shipped it "pending
   licensing" and never documented the swap. Half the 400 evaluated reviews contain none of its
   words, and five words supply 42% of the matches (VERIFIED).
4. **Chroma on published norms.** Scored against the Glasgow Norms (Scott et al., 2019), the
   shipped chroma reaches ρ 0.157 on 4,000 held-out reviews, against 0.217 for the placeholder it
   was trained on. It tracks the sentiment label (−0.357) and review length (+0.245) more strongly
   than concreteness, and it barely varies: SD 1.2 on a 0–128 scale (VERIFIED). The committed
   0.331 came from a favourable 400-review draw: only 0.4–0.7% of 400-review draws from the same
   4,000 reach it, and their median is 0.216 (VERIFIED).
5. **The control and thresholds cannot fail usefully.** The noise control is an untrained network
   of a different architecture whose output is nearly one colour (hue in 2 of 16 bins). The hue
   threshold of 0.02 sits between the 97th and 99th percentiles of the structured hue's own chance
   distribution at 400 reviews. All three thresholds were added in the same commit as the result
   that passed them, with no stated rationale (VERIFIED, READ).
6. **Lightness↔sentiment holds.** Point-biserial 0.600 on 4,000 held-out reviews, against 0.157 for
   the 97.5th percentile of 50 untrained networks, 0.186 for the best label-free projection and
   0.649 for a logistic probe on the full embedding. Lightness carries almost no concreteness
   (−0.010) or length (−0.077) (VERIFIED).

This spec re-tests every axis against an independent signal with controls that can fail, and
rewrites every claim from the result. It changes no trained model the project ships. Making the
axes carry their meanings, by rebalancing the loss, choosing checkpoints on the axes and training
chroma on real norms, is a separate follow-up (Decision 1); the investigation's exploratory
evidence for it is recorded under Out of Scope.

## User Stories

- As a reader of the README, I want each colour-axis claim to state what it was scored against,
  how large it is and whether it beats controls that could have matched it, so that "lightness
  tracks sentiment" and "hue tracks topic" mean what they say.
- As an evaluator of this project, I want hue scored against real topic labels and chroma against
  published concreteness norms, so that neither axis is graded against its own training signal or
  a label it was never meant to carry.
- As a researcher, I want a null distribution, a label-free reference and a full-embedding
  reference beside every score, so that I can tell signal from chance, see whether training added
  anything a fixed projection lacks, and see what the full embedding holds about the same signal.
- As a maintainer, I want the documented `interpretability` command to reproduce the committed
  report, and the placeholder lexicon to be named for what it is.

## Acceptance Criteria

### Signals

- [ ] Given a structured projector trained on AG News or 20 Newsgroups by the shipped recipe
      (`sentiment_source: none`), when `interpretability` runs, then hue is scored against that
      corpus's gold topic labels on its test split, and the IMDB label is never passed as a topic.
- [ ] Given the shipped IMDB projector, when `interpretability` runs, then lightness is scored
      against the IMDB sentiment label, chroma against Glasgow concreteness, and hue against the
      IMDB sentiment label as a diagnostic row labelled as such, never as a topic score.
- [ ] Given a review, when its concreteness is scored, then it is the mean Glasgow concreteness of
      its words that appear in the norms, rescaled from 1–7 to 1–5, and 3.0 when none appears.
      Sense-disambiguated entries such as `bank (money)` are skipped; matching is on lower-cased
      `[a-z]+` tokens, as in the placeholder adapter.
- [ ] Given a document, when its length signal is computed, then it is the count of its
      whitespace-separated tokens.
- [ ] Every signal scores the whole document, although the embedding reads at most its first 256
      word-pieces; the report says so, as spec 044's reports do for their whole-text rows.

### Statistics and intervals

- [ ] Given hue and a categorical signal, when an association is scored, then it is the adjusted
      mutual information between the signal and 16 equal hue bins (`structured_mapper.num_clusters`)
      with the existing edges at −π + k·2π/16.
- [ ] Given lightness or chroma and a binary signal, the association is the point-biserial
      correlation; with a continuous signal, Spearman's ρ. A constant input scores 0.0 without a
      warning under `-W error`.
- [ ] Given a scored row, when its interval is reported, then it comes from 1,000 bootstrap
      resamples of the test documents. Each row draws from a fresh
      `numpy.random.default_rng(config.training.seed)`, and each resample's index set is shared by
      the structured and label-free scores (paired). Each bound is the 2.5th or 97.5th percentile of
      the bootstrap distribution minus its bias (bootstrap mean − full-sample estimate). The report
      states the method.

### Controls and references

- [ ] Given a dataset, when a row is scored, then the same statistic is computed for 50 untrained
      networks of the structured architecture (seeds 0–49), and the row reports the 97.5th
      percentile of their absolute scores.
- [ ] Given the training split the projector was trained on, when the label-free reference is
      computed, then PCA with three components is fitted on its embeddings, and two label-free Lab
      projections are scored: the components in variance order on (L, a, b), and the top two on
      (a, b) with the third on L. Each component is standardised by its training SD (L = 50 +
      12.5·z, a and b = 25·z). The row reports the stronger absolute score of the two.
- [ ] Given the training split, when the full-embedding reference is computed, then it is a
      logistic regression on the 384-dim embedding for sentiment (scored as the point-biserial of
      its predicted probability), a ridge regression for concreteness (Spearman of its prediction)
      and a multinomial logistic regression for topic (AMI of its predicted class). It is reported
      as context, never gated. The report says that for hue it is not a ceiling on the same scale:
      hue's AMI also depends on how evenly it fills its 16 bins (four AG News topics nested
      perfectly but spread evenly over 16 bins score about 0.67), while the probe predicts the
      class directly.
- [ ] The single seed-42 noise control and the `unconstrained` control, which loads the AG News
      projector trained on topic labels, are removed.

### Verdict facts

- [ ] Given a claimed row, when the report is written, then it states three facts instead of a
      verdict word. Every claimed row claims a positive association (lightness rises with positive
      sentiment, chroma with concreteness, hue's AMI exceeds chance), so the claimed score keeps its
      sign; untrained and label-free scores are taken as absolute values, because the sign of an
      untrained network or a principal component is arbitrary.
  - **above untrained networks**: the interval's lower bound exceeds the untrained 97.5th
    percentile;
  - **beyond the label-free reference**: the paired-bootstrap interval of (score − |label-free
    score|) lies above 0;
  - **specific** (lightness and chroma only): the claimed signal's absolute association is the
    largest of sentiment, Glasgow concreteness and length on the same documents, by point
    estimate. The placeholder score is reported beside them and is not a rival.
- [ ] No hand-set margin or threshold flag remains, and the words VALIDATED and FALSIFIED leave the
      report, the CLI and the domain model.

### The committed report

- [ ] Given `./bin/generate --only interpretability` on the development VM, then
      `reports/interpretability.md` holds, at 4,000 test documents per dataset and 2,000 training
      documents:
  - a claimed-axes table with these rows (VERIFIED by the confirmation run; given the same
    weights and embeddings, the implementation must reproduce every value at the precision shown:
    scores, differences and specificity to four decimals, intervals and references to three,
    spreads to one):

    | Axis ↔ signal | Dataset | Score [95%] | Untrained p97.5 | Label-free | Difference [95%] | Full embedding | Above untrained | Beyond label-free | Specific |
    |---|---|---|---|---|---|---|---|---|---|
    | lightness ↔ sentiment (pb) | IMDB | 0.6002 [0.581, 0.619] | 0.157 | 0.186 | +0.4138 [0.383, 0.443] | 0.649 | yes | yes | yes |
    | chroma ↔ concreteness (ρ) | IMDB | 0.1570 [0.126, 0.187] | 0.116 | 0.053 | +0.1036 [0.062, 0.145] | 0.526 | yes | yes | no |
    | hue ↔ topic (AMI) | AG News | 0.3084 [0.297, 0.321] | 0.041 | 0.355 | −0.0468 [−0.058, −0.036] | 0.667 | yes | no | n/a |
    | hue ↔ topic (AMI) | 20 Newsgroups | 0.1843 [0.176, 0.192] | 0.023 | 0.255 | −0.0704 [−0.081, −0.060] | 0.573 | yes | no | n/a |

  - a diagnostic row: hue ↔ IMDB sentiment (AMI) 0.1493 [0.136, 0.163], untrained 97.5th
    percentile 0.012;
  - a specificity table for the shipped IMDB projector: lightness and chroma against sentiment,
    Glasgow concreteness, the placeholder list it was trained on, and length, signed. Expected:
    lightness 0.6002 / −0.0099 / −0.0512 / −0.0767; chroma −0.3568 / 0.1570 / 0.2165 / 0.2447;
  - each axis's spread on the IMDB test documents: lightness SD 7.0 (p5–p95 36.6–58.8), chroma SD
    1.2 (p5–p95 70.6–74.5), hue bins used 14 of 16;
  - the method, the norms' citation and licence, library versions and a Reproduce command that
    regenerates the file byte for byte apart from the provenance line.
- [ ] The prose states that each projector was trained once, at seed 42; that the hue rows score
      projectors trained on the corpus they are scored on, while the shipped projector's hue has no
      topic label to be scored against; and that the embedding reads at most 256 word-pieces of a
      review while concreteness and length score all of it.

### Training path

- [ ] Given `--mapper-type structured` and `--source dataset`, when `train` loads data, then it
      loads the configured dataset's training split through its adapter, and uses the labels as
      sentiment only when `sentiment_source: labels`. `--dataset-path` then feeds only the
      unconstrained mapper, and `docs/cli.md` says so.
- [ ] `train`'s dataset map keys 20 Newsgroups as `newsgroups`, like every other command and
      `configs/newsgroups_run.yaml`.
- [ ] `configs/interpretability_ag_news.yaml` and `configs/interpretability_newsgroups.yaml` copy
      `configs/interpretability.yaml` with their dataset name and `sentiment_source: none`. A test
      fails if the three configs differ anywhere else, or if a config names a concreteness resource
      that is not bundled.

### Lexicons

- [ ] `resources/concreteness_norms.tsv` becomes `resources/concreteness_placeholder.tsv` with
      identical content, and `BrysbaertConcretenessLexicon` becomes `TsvConcretenessLexicon` in
      `tsv_concreteness_lexicon.py`. The config default and the three `configs/interpretability*.yaml`
      follow. The rename is byte-identical, so the shipped projector's training targets do not
      change.
- [ ] A `GlasgowConcretenessLexicon` adapter reads the Glasgow supplementary CSV (two header rows;
      word in column 0, concreteness mean in column 11) from a path, implements
      `ConcretenessLexicon`, and is tested on a small fixture in the same format.
- [ ] The Glasgow file is not committed. `bin/generate` downloads it from the publisher's
      supplementary-material URL,
      `https://static-content.springer.com/esm/art%3A10.3758%2Fs13428-018-1099-3/MediaObjects/13428_2018_1099_MOESM2_ESM.csv`,
      into the git-ignored `artifacts/lexicons/glasgow_norms.csv` and checks its SHA-256
      (`30d7776eed9219767f8a6aabdf95d7120cd050ddeab431acef13d435807bbc39`) before use; a mismatch
      prints both sums and stops the stage. No test or CI job downloads it.

### Compass and figures

- [ ] `compass` and `reports/story_compass.md` no longer say that "lightness tracks sentiment,
      chroma tracks concreteness, and hue tracks topic". They say the colour is read through the
      structured mapper and point to `reports/interpretability.md` for what each axis is shown to
      carry.
- [ ] The narrative-arc panels are titled `Lightness`, `Chroma` and `Hue (deg)`.
- [ ] Every per-beat number in `reports/story_compass.md` is unchanged; only its prose and the
      figure's panel titles change.

### Committed numbers that must not move

- [ ] `artifacts/models/structured_projector.pth` keeps its SHA-256 (`399f18cb…f2f4`) and is not
      retrained.
- [ ] No report other than `reports/interpretability.md` and `reports/story_compass.md`, and no
      figure other than `reports/figures/story_compass.png`, changes.

### README and docs

- [ ] The README's "Interpretable axes" section states the four claimed rows, the hue leak and
      chroma's specificity and spread, in the words of Decision 7. It gives the reproduce command
      from `bin/generate`, including `--max-samples`.
- [ ] The README's article table row becomes "Partial: lightness tracks sentiment; hue carries
      topic only when trained on the corpus, and less than an untrained PCA projection; chroma
      carries a weak, non-specific concreteness signal".
- [ ] The README compass paragraph drops the three-axis sentence and notes that on this projector
      hue moves with lightness.
- [ ] `docs/design.md`: the ports table names `AxisAssociationEstimator` and
      `InterpretabilityReferences` with their adapters, and both lexicon adapters; the metrics
      sentence names AMI; the Falsifiability paragraph describes the untrained null, the label-free
      reference and the three facts; the aggregation paragraph calls chroma "the axis trained
      toward concreteness"; the Future work bullet points to the recipe follow-up.
- [ ] `docs/cli.md`: the structured-mapper paragraph no longer says neighbouring hues carry
      neighbouring meanings (the circle puts the two ends of the PCA order 22.5° apart) or calls
      the placeholder Brysbaert; the `interpretability` section describes the signals, the
      untrained null, the two references and the three facts, gives the command from CLI Impact,
      lists the new flags and their defaults, and gives the norms' URL, SHA-256 and target path
      for placing a verified copy by hand; the compass section drops the three-axis sentence.
- [ ] Guard tests, on whitespace-normalised text, keep "VALIDATED", "hue↔topic NMI", "Brysbaert
      concreteness lexicon", "hue tracks topic", "chroma tracks concreteness", "negative control"
      and "reported as a falsification" out of `README.MD`, `docs/design.md` and `docs/cli.md`, and
      require "Glasgow" in the README and `docs/design.md`.
- [ ] `.specs/ROADMAP.md` records spec 045. `.claude/CLAUDE.md` changes only as Decision 12
      records.

### Gate

- [ ] Every commit's tree passes `tox` in a clean worktree without `artifacts/` and `documents/`, at
      100% coverage with every static gate green.

## Hexagonal Layer Impact

### Domain Layer (`src/colors_of_meaning/domain/`)

- `model/interpretability_report.py` — rewritten. `AxisAssociation` (axis, signal, dataset,
  statistic, score and interval, untrained 97.5th percentile, label-free reference, difference and
  its interval, full-embedding reference) with `above_untrained_networks` and
  `beyond_label_free_reference`; `AxisSpecificity` (an axis's signed associations with each
  signal; it rejects a missing rival) with `is_specific`; `AxisSpread`; and
  `InterpretabilityReport` holding claimed rows, diagnostic rows, specificity and spread.
  `InterpretabilityScores`, `InterpretabilityThresholds`, `INTERPRETABILITY_AXES`,
  `falsified_axes` and `is_validated` are removed.
- `model/association_request.py` — new: the inputs one row is estimated from, validated for
  matching lengths.
- `service/interpretability_evaluator.py` — the port becomes `AxisAssociationEstimator`: score one
  axis of a set of colours against one signal, and estimate a full `AxisAssociation` from the
  structured colours, the untrained colours, the label-free colours and the full-embedding
  prediction.
- `service/interpretability_references.py` — new port: label-free Lab projections and
  full-embedding predictions fitted on a training split.
- `service/concreteness_lexicon.py` — unchanged.

### Application Layer (`src/colors_of_meaning/application/`)

- `use_case/evaluate_interpretability_use_case.py` — rewritten. It takes a sentiment corpus (the
  shipped projector, its train and test samples) and topic corpora (a projector and train and test
  samples each); embeds each sample once; derives signals (sentiment labels, topic labels, Glasgow
  concreteness, the placeholder score and length); builds untrained mappers through an injected
  factory; and assembles the report. It never passes one label as two signals.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

- `evaluation/sklearn_interpretability_evaluator.py` — implements `AxisAssociationEstimator`: AMI,
  point-biserial, Spearman, the paired bootstrap and the bias-corrected intervals.
- `evaluation/sklearn_interpretability_references.py` — new: the two PCA projections, logistic and
  ridge probes.
- `ml/brysbaert_concreteness_lexicon.py` → `ml/tsv_concreteness_lexicon.py` (renamed class);
  `ml/glasgow_concreteness_lexicon.py` — new.
- `ml/color_mapper_factory.py`, `ml/structured_pytorch_color_mapper.py` — follow the rename.
- `visualization/matplotlib_figure_renderer.py` — neutral narrative-arc panel titles.
- `resources/concreteness_norms.tsv` → `resources/concreteness_placeholder.tsv`.

### Interface Layer (`src/colors_of_meaning/interface/`)

- `cli/interpretability.py` — new flags, wiring and report writer.
- `cli/train.py` — the structured dataset path and the `newsgroups` key.
- `cli/compass.py` — the report prose.

### Shared Layer (`src/colors_of_meaning/shared/`)

- `synesthetic_config.py` — the `concreteness_resource` default follows the rename.

### Outside `src/`

- `configs/interpretability.yaml` (resource name), `configs/interpretability_ag_news.yaml` and
  `configs/interpretability_newsgroups.yaml` (new).
- `tox.ini` — the `interpretability` environment's description stops saying "against a negative
  control".
- `bin/generate` — fetch and verify the norms, train the two topic projectors, the new
  `interpretability` command.
- `reports/interpretability.md`, `reports/story_compass.md`, `reports/figures/story_compass.png`.
- `README.MD`, `docs/design.md`, `docs/cli.md`, `.specs/ROADMAP.md`, and `.claude/CLAUDE.md` per
  Decision 12.

## API Contracts

None. No endpoint changes.

## CLI Impact

`interpretability`:

```bash
tox -e interpretability -- --config configs/interpretability.yaml \
  --structured-model artifacts/models/structured_projector.pth \
  --topic-datasets ag_news newsgroups \
  --topic-models artifacts/models/structured_ag_news.pth artifacts/models/structured_newsgroups.pth \
  --concreteness-norms artifacts/lexicons/glasgow_norms.csv --max-samples 4000
```

- New: `--topic-datasets` (`ag_news newsgroups`), `--topic-models` (one path per topic dataset,
  same order), `--concreteness-norms` (`artifacts/lexicons/glasgow_norms.csv`), `--null-seeds`
  (`50`), `--bootstrap-resamples` (`1000`).
- Changed: `--max-samples` defaults to `4000`, so the documented command reproduces the report.
- Removed: `--dataset`, `--control`, `--control-model` and the three margin flags.
- The training-split size and the seed come from the config (`dataset.max_samples`,
  `training.seed`).

`train`: with `--mapper-type structured`, the configured dataset is loaded (see Training path).

## Dependency Injection

The interpretability CLI composes its graph by hand, as every CLI does today. It binds
`AxisAssociationEstimator` → `SklearnInterpretabilityEvaluator`, `InterpretabilityReferences` →
`SklearnInterpretabilityReferences`, `ConcretenessLexicon` → `GlasgowConcretenessLexicon` and
`TsvConcretenessLexicon`, and an untrained-mapper factory over `create_color_mapper("structured",
config)` with the seed overridden. No Lagom registration changes.

## Observability

The use case logs one INFO event per scored row and one summary event, each with a `correlation_id`
(stdlib logger and `uuid4`, as today). A row event carries the axis, signal, dataset, score,
interval, untrained 97.5th percentile, label-free reference and the row's two facts; the summary
carries the row count and each axis's specificity. `bin/generate` prints the norms' checksum
result.

## Evidence from the investigation

Three of the four strands reproduced the committed report exactly through the CLI's own `main()`,
and the fourth strand's verifier reproduced it through the use case (all six scores to four
decimals), each before measuring anything new; every strand was checked by an adversarial
verifier. A confirmation run then measured this spec's design on the exact samples. Facts are tagged
VERIFIED (measured), READ (code or documents) or INFERRED.

**The shipped projector and its training.**
- `artifacts/models/structured_projector.pth` is the epoch-index-0 checkpoint (one epoch of 100),
  chosen by the most negative structure-preservation ρ on 256 training embeddings. Retraining with
  `configs/interpretability.yaml` selects the same epoch and reproduces the weights to 2.5e-7 and
  the scores exactly (VERIFIED).
- The hue term is about 0.05% of the loss. The shipped model misses its hue targets on the training
  split by a median 65°; even at the last epoch, when lightness and chroma reach a training R² of
  0.99, the median miss is 60° (VERIFIED).
- Hue targets are 2π·rank/16, which sit exactly on the evaluator's bin edges; the rank comes from a
  1-D PCA of the cluster centroids wrapped onto a circle, so ranks 0 and 15 are 22.5° apart (READ,
  VERIFIED arithmetic). For this recipe the edge placement moves held-out NMI by at most 0.009
  (VERIFIED).

**Hue.**
- On IMDB, hue's NMI with the sentiment label is 0.151 on 4,000 test reviews, while the KMeans
  target clusters hue is trained toward carry only 0.040 NMI with that label. On 2,000 test
  reviews, retraining without the sentiment target drops hue's NMI with the label from 0.157 to
  0.018 (each run's selected checkpoint; at matched epoch 0, 0.157 to 0.0003) (VERIFIED).
- Topic projectors, three seeds each, held-out NMI on 2,000 documents: AG News 0.310–0.319,
  20 Newsgroups 0.205–0.231. Every one loses to the PC1–PC2 angle at every bin count tried (4, 8,
  16, 16 shifted by half a bin, 32, and 20), by 0.035–0.094 (VERIFIED). KMeans with 16 clusters on
  the full embedding, also a 16-way partition and also label-free, scores AMI 0.412 and 0.510 at
  4,000 documents (VERIFIED).
- The shipped IMDB projector on AG News and 20 Newsgroups: AMI 0.056 and 0.056 at 4,000 documents.
  Both clear the untrained 97.5th percentile (0.041, 0.023). At 2,000 documents its AG News NMI
  (0.058) is no different from an untrained random linear projection (difference −0.006, 95% CI
  [−0.019, +0.008]), and its 20 Newsgroups NMI (0.087) is just above random projections
  (0.058–0.064) (VERIFIED). It is a transfer test and is not used for the claim.

**Chroma and the lexicon.**
- Placeholder facts in Overview item 3 (VERIFIED). Its data file is `concreteness_norms.tsv`; the
  adapter's module and class (`brysbaert_concreteness_lexicon.py`, `BrysbaertConcretenessLexicon`),
  `docs/cli.md`:58–59, `docs/design.md`:52 and `interpretability.py`:157–158 call it Brysbaert
  (READ).
- Against real norms on the 400 committed reviews, the shipped chroma scores 0.172 (Brysbaert,
  content words) and 0.188 (Glasgow, content words). Controlling for the placeholder score leaves
  0.072 and 0.082, about one null SD: what chroma carries of real concreteness is mostly what the
  placeholder shares with it (VERIFIED).
- Glasgow processing choices, on the 4,000 reviews: all bare words give ρ 0.157, removing
  scikit-learn's stop words gives 0.168, and no review is left without a match either way.
  That stop list also removes concrete nouns (fire, mill, system, top, bottom) (VERIFIED).
- Through the 4,096-colour codebook, the committed chroma's association with the placeholder falls
  from 0.331 to 0.072 on the 400 reviews: the axis barely survives quantisation (VERIFIED).
- The embedding reads the first 256 word-pieces; 44.2% of the 4,000 IMDB test reviews are longer.
  Scoring Glasgow and length on the embedded window instead of the whole review moves
  chroma↔concreteness from 0.157 to 0.172 and chroma↔length from 0.245 to 0.252; sentiment
  (−0.357) stays chroma's strongest association. Lightness↔concreteness moves from −0.010 to
  −0.0005 and lightness↔length from −0.077 to −0.093. No fact changes (VERIFIED).

**Controls and thresholds.**
- The seed-42 noise control outputs L 47.9–48.5 and puts hue in 2 of 16 bins (VERIFIED). Across
  100 untrained projectors of that architecture, chroma's ρ with Brysbaert content-word norms spans
  [−0.12, 0.15] (2.5–97.5%) at 400 reviews, so one seed can bias a margin either way (VERIFIED).
- The 0.02 hue margin sits between the 97th and 99th percentiles of the structured hue's
  label-permutation null at 400 reviews (p95 0.016, p99 0.021) (VERIFIED). `git log -S` finds the
  margins first in ec46228, the commit that produced the passing report (READ).

**Reproducibility.**
- `README.MD`:194 and `docs/cli.md`:274–275 omit `--max-samples`; the CLI default of 500 gives
  0.1439 / 0.5930 / 0.3181 and overwrites the report (VERIFIED).
- `train` cannot train a structured mapper on a configured dataset without using its labels as
  sentiment: with `sentiment_source: none` it reads `--dataset-path` (`data/train.txt`, not
  committed) and ignores `dataset.name` (`train.py`:203–216). It keys 20 Newsgroups as
  `20newsgroups` while `configs/newsgroups_run.yaml` and every other command use `newsgroups`
  (READ).

**Licences** (not legal advice).
- Glasgow Norms: the article is CC BY 4.0. Whether that covers the supplementary CSV is not stated;
  the file downloads from the publisher without a login. Not redistributing it avoids the
  question (VERIFIED, INFERRED).
- Brysbaert et al. (2014): the authors' page licensed the ratings CC BY-NC-ND 3.0, and that page
  now returns 404; the publisher's supplementary file is an `.xlsx` (VERIFIED). Third-party MIT
  mirrors cannot be traced to the authors (VERIFIED).
- The repository is MIT (READ).

**Cost.** The confirmation run took 146 s, mostly embedding the 12,000 test documents; training
each topic projector takes 12–15 s on a lightly loaded VM (VERIFIED). The stage, with its training
samples embedded too, should take under 10 minutes (INFERRED).

## Out of Scope (recorded follow-ups)

- **Make the axes carry their meanings (spec 046).** Exploratory evidence from the investigation,
  one to four seeds each, not confirmatory:
  - With the hue weight raised to 1,000, hue fits its cluster targets (mean cosine 0.99) and its
    NMI with the IMDB label falls to 0.023 at 4,000 reviews, while lightness (0.585) and chroma
    (0.219 against the placeholder) survive.
  - With lightness and chroma weights of 1e-3, or hue-only training, last-epoch 20 Newsgroups hue
    beats the PC1–PC2 angle by 0.045–0.10 NMI; on AG News it ties (−0.036 to +0.017).
  - The structure-preservation selector picks epoch 0 in every rebalanced or hue-only run, before
    hue learns anything; hue models need another selection rule.
  - Trained on real norms, held-out chroma on the 400 committed reviews reaches 0.46–0.55 against
    content-word Brysbaert and Glasgow norms across four seeds, close to a ridge probe trained on
    the same 2,000 documents (0.55–0.56 on those 400 reviews).
  - Retraining the shipped projector moves the compass, whose drift threshold (48.2) was set for
    this projector, and the book-generation figure.
  - Hue targets on bin edges, the circular wrap of the PCA order, a perceptible chroma range and
    several training seeds belong there too.
- Bundling the Glasgow CSV once its licence is confirmed.
- `docs/design.md`:178 says training "regenerates bit-identical weights"; the IMDB retrain differs
  by up to 2.5e-7 (VERIFIED). It belongs with the determinism claims.
- `--source dataset` still trains the unconstrained mapper from `--dataset-path`.
- `train` logs "Configured structured mapper honest axes"; `generate_book_use_case.py`:134–139 asks
  the model to keep "mood, level of concreteness, and subject matter".
- `README.MD`:391–393 says one book run had "lightness and hue dipping through the flashback and the
  crisis". It reports one run's measured values, names no axis meaning, and stays.
- The git-ignored `reports/linkedin_post_2.md` says "vividness tracked concreteness at 0.33". If a
  post with that line was published, it is outside the repository.

## Decisions

Each item gives the recommendation first.

1. **Re-test and rewrite the claims now; fix the recipe in a follow-up spec (recommended).**
   - The review's finding is that the claims outrun the evidence. Measuring the shipped recipe
     against independent signals answers it, and every claim then follows a measurement.
   - Fixing the recipe changes the shipped projector, which moves the compass report, its
     calibrated threshold and the book-generation figure. Kept apart, it is one reviewable change,
     and it can be tested against this spec's harness instead of being tuned on it.
   - Alternatives: (a) fix and re-test in one spec, using the exploratory evidence above; (b)
     rewrite the docs only, which leaves hue untested against topic and chroma untested against
     real norms.
2. **Topic comes from AG News and 20 Newsgroups, scored on projectors trained on each corpus by the
   shipped recipe (recommended).** No dataset in the repository has both topic and sentiment
   labels, so one projector cannot carry all three tests. Scoring the IMDB projector on those
   corpora is a transfer test that cannot separate a weak recipe from domain shift (0.056 on both).
3. **Concreteness comes from the Glasgow Norms, fetched and checksummed, never committed
   (recommended).** Its article licence is CC BY 4.0, it covers every evaluated review, and it
   needs no new dependency. Brysbaert's NC-ND terms, dead authors' URL and `.xlsx` format rule it
   out. The placeholder is renamed and keeps training the shipped projector until the follow-up.
4. **Glasgow is used as published, minus sense-disambiguated duplicates, rescaled to 1–5, over
   the whole review (recommended).** A stop list adds an arbitrary choice for +0.011 and drops
   concrete nouns. The 1–5 scale keeps the adapter's neutral 3.0 and the mapper's clip valid for
   the follow-up. Scoring only the embedded window would follow the model more closely, but no
   fact changes either way (Evidence), and the claim is about the document.
5. **AMI for hue, correlations elsewhere, 16 bins at the existing edges (recommended).** NMI's
   chance level depends on how many bins a mapper occupies, which is what made the near-constant
   noise control look like a floor. Moving the bins or the targets belongs with the recipe.
6. **Controls that can fail (recommended).** A null of 50 untrained same-architecture networks
   answers "is it signal"; the label-free PCA reference answers "did training add anything"; the
   full-embedding probe shows what the embedding holds about the signal. Two PCA projections are
   scored and the stronger is used, because the conclusion for hue otherwise depends on which
   plane is picked (0.243 against 0.355 on AG News). The probe is never a gate: for lightness and
   chroma it is on the axis's scale, but hue's AMI also depends on how evenly hue fills its bins.
7. **Three facts instead of a verdict (recommended).** The margins were set after the result and
   the hue margin sits at chance. The README states, per axis, the score and interval, and which
   of the three facts hold:
   - lightness tracks sentiment, beyond every control, and specifically;
   - chroma carries a weak concreteness signal, above untrained networks and the label-free
     reference, but tracks sentiment and length more strongly and barely varies;
   - hue carries topic when trained on the corpus, but less than the angle of the embedding's top
     two principal components; on the shipped IMDB projector it carries the sentiment label.
   The alternative, keeping margins, would need thresholds chosen before seeing results, which is
   no longer possible for this data.
8. **4,000 test documents per dataset (recommended).** At 400 the chroma score was a favourable
   draw. Training samples stay at 2,000 so no projector moves.
9. **Bias-corrected bootstrap intervals (recommended).** Resampling with replacement inflates AMI:
   on 20 Newsgroups the plain percentile interval [0.187, 0.204] excludes its own estimate
   (0.184). Subtracting the bootstrap bias removes the shift. For the claimed correlation rows
   the bias is under 0.001, enough to move only the third decimal of a bound.
10. **`train` loads the configured dataset for the structured mapper (recommended).** Today the
    only way to train a topic projector without using topic ids as sentiment is to export each
    corpus to an uncommitted one-document-per-line file, which splits multi-line 20 Newsgroups
    posts unless their newlines are flattened. Anyone training a structured mapper from
    `--dataset-path` must now put the text in a dataset; `docs/cli.md` says so.
11. **The compass defers to the report (recommended).** Its prose and panel titles stop asserting
    meanings; its numbers do not move, because its projector does not.
12. **`.claude/CLAUDE.md`:13 needs your approval.** It reads "Structured Mapping: Self-supervised
    variant where hue encodes semantic clusters, lightness encodes sentiment, chroma encodes
    concreteness". Lightness is label-supervised and the other two encodings are not shown.
    Proposed: "**Structured Mapping**: Variant trained toward unsupervised semantic clusters
    (hue), sentiment labels (lightness, opt-in) and a concreteness lexicon (chroma);
    `reports/interpretability.md` records what each axis is shown to carry". Without approval the
    line stays.
13. **Work on branch `045-colour-axes`**, created from `main` with no commits yet. Commit in the
    PLAN's six commits, gating each tree with `tox`, and open a PR without attribution lines.

## Verification of the implementation

The implementation was verified on the development VM on 2026-12-17 and 2026-12-21, with the tox
environment from `uv.lock`:

- **Gate after every commit.** Each commit's tree was checked out into a clean worktree, without
  `artifacts/` and `documents/` as in CI, and passed a full `tox -r` at 100% coverage with every
  static gate green and semgrep at 0 findings: 2,275, 2,296, 2,417, 2,420, 2,420 and 2,425
  passed, 4 skipped each, against 2,263 on `main`. After `main` took three dependency and workflow
  updates, the six commits were rebased onto it, and their trees passed again on 2026-12-21 with
  the same counts.
- **Tests that can fail.** The fourteen mutants in the PLAN's testing strategy, applied one at a
  time to commit 3's code, were each caught by at least one test. The folded difference first
  survived: bias correction re-centres a folded distribution on the unfolded estimate, so the fold
  shows only when the score's resamples straddle zero, and a test on such a score now catches it.
  The domain numerics rule, rewritten as a predicate, fails when the association request imports
  scikit-learn. The five docs guards fail on `main`'s README.MD, `docs/design.md` and
  `docs/cli.md`.
- **Norms fetch.** With `curl` stubbed, `fetch_concreteness_norms` downloads and verifies an
  absent file, reuses a verified one without downloading, re-downloads a corrupted one, and on a
  checksum mismatch prints both sums, removes the download and exits 1. The real download from the
  publisher matched the pinned SHA-256.
- **Regeneration.** `./bin/generate --only compass` took 13 s and `--only interpretability`
  363 s, including the download and both topic trainings. A script compared the four claimed
  rows, the diagnostic row, both specificity rows and the spread line with the values this SPEC's
  acceptance criteria record for the committed report: every printed decimal matches. The three
  runs after the last change to the report's text, the last of them after the review fixes
  below, wrote byte-identical reports. The shipped projector kept its SHA-256 (`399f18cb…f2f4`),
  and both topic projectors hold the investigation's weights, tensor for tensor. Only
  `reports/interpretability.md`, `reports/story_compass.md` and
  `reports/figures/story_compass.png` changed; every compass beat row equals `main`'s, and the
  figure changed only in its three y-axis labels.
- **Found while implementing.** 135 test names that this branch adds or rewrites had no `when`
  clause: 134 new names, and `main`'s `test_should_be_abstract`, whose test was rewritten. Each
  was renamed in the commit that adds or rewrites it; test names the branch does not touch keep
  `main`'s naming. The report's
  first paragraph said every axis was scored against a signal it was not trained on, which is
  false for lightness; it now names each axis's signal, and a test rejects the old sentence.
- **Review.** An adversarial review covered five areas (statistics, wiring, claims, tests and the
  pipeline), and a second agent tried to refute each finding. It confirmed 17 of 20 findings,
  which come to eleven distinct defects:
  - nine gaps where a mutant survived every test: three of the six channel-to-component
    assignments of the label-free projections; the stronger label-free projection when it comes
    first or is sign-reversed; standardising by the training SD; the hue bin edges (a half- or
    quarter-bin shift); the training labels of the two hue probes; the axis and colours the
    specificity rows are scored on; the CLI passing the cluster count, the resample count and
    both seeds; `main` passing `--max-samples` to every corpus; and the Glasgow header skip,
    whose test could not fail because the header rows do not parse anyway. Each now has a test,
    and 22 mutants built from the reviewers' reports are each caught;
  - the specificity table printed its values in the dict's insertion order under a fixed header;
    it now reads each column by its signal, and the report's bytes did not change;
  - with `--retrain`, a run that included both stages trained each topic projector twice. The
    interpretability stage now trains only a missing topic projector, and only when the models
    stage is not in the run. A harness with `tox` stubbed counts at most one training per
    projector in eight combinations of `--retrain`, `--only` and projectors already present; the
    old stage counted two whenever both stages ran with `--retrain`.
  - Two of the three refuted findings were upheld later. They said that "hue carries topic only
    when trained on the corpus" and the README's "carries the sentiment label instead" deny the
    shipped projector any topic signal, when its hue scores AMI 0.056 on both topic corpora,
    above the untrained structured networks (0.041 and 0.023). The verifier refuted them because
    random linear projections of the embedding reached about 0.06. The fact-check below
    recomputed fifty of them (seeds 0 to 49) on the same documents: their 97.5th percentiles are
    0.053 on AG News and 0.055 on 20 Newsgroups, and their medians 0.023 and 0.032. The shipped
    projector sits just above those percentiles, though one of the fifty scores higher on each
    corpus, and with 250 projections 2.4% and 3.2% of them reach it. So the README article row
    and `docs/design.md` say "hue carries topic when trained on the corpus", without "only",
    which departs from the wording under README and docs above, and the README drops "instead".
  - Declined: that `--only interpretability` on a fresh clone fails without the shipped
    projector, which the models stage provides. That is the design on `main`, since this spec
    does not retrain the shipped projector.
- **Fact-check.** An independent agent checked the six commit messages, the PR description and
  this section against the commit trees, the gate logs, the reports and the harnesses. It
  confirmed every count and report value, re-ran all 36 mutants against the rebased third commit
  (each caught), and found fifteen problems, most of wording or attribution, all fixed. Among
  them: the PR title said every axis is scored against a signal it was not trained toward; the
  compass strings are y-axis labels, not titles; and the third and fourth commits left
  `bin/generate` passing interpretability flags their CLI no longer accepts, so the
  `bin/generate` change moved from the fifth commit into the third. A second pass over the
  revised text found seven more, all fixed. Among them: the README's reason for hue moving with
  lightness on the shipped projector (that its hue carries the sentiment label) was not shown.
  The pass measured the coupling at a circular-linear correlation of 0.93, and 0.90 within each
  sentiment class, so the README keeps the coupling and drops the reason. And the
  `interpretability` tox environment's description claimed an independent signal for every axis;
  it now names each axis's signal.
