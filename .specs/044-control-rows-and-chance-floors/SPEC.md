# Feature: Control rows and chance floors for the result tables

## Overview

The README credits the colour *distribution*: "a document becomes a distribution of colors, and
that distribution still classifies, retrieves, and reads as an image". The evidence behind that
claim shows two things only. The colour histogram trails TF-IDF and HNSW, and it scores above
nothing in particular. No table compares the histogram with a simpler colour representation or
with chance. Four other claims rest on the same gap:

- the compression claim ("storing 1,024× less per token");
- the ranking claim ("compared by perceptual Earth-Mover distance … rather than by cosine
  similarity");
- the retrieval numbers, which are quoted without a floor;
- the authorship sentence "That gap is what 12 bits per sentence costs".

The 2026-12-14 review measured the missing controls on the shipped models (findings 2, 6, 10 and
11). Its fix #3 is: "Add the control rows (one colour per document, full embeddings, chance
floors) and reword the five overstated README sentences". This spec's investigation re-measured
every control on the exact committed cells. The review's AG News harness had used 1,000 of the
4,000 queries and did not cover IMDB or 20 Newsgroups; its authorship values reproduce exactly.

1. **One colour per document is not distinguishable from the histogram.** The control embeds
   each document's whole text, maps it through the same projector to one Lab colour (three
   floats), and votes over its nearest references by Euclidean Lab distance. That distance is the
   exact Earth-Mover distance between two one-colour documents. On the committed cells, under
   this spec's vote rule:
   - AG News: 0.8175 against the histogram's 0.8157;
   - IMDB: 0.5267 against 0.5333;
   - 20 Newsgroups: 0.1633 against 0.1783;
   - authorship: 0.1220 against 0.1083.

   Every gap is smaller than two standard errors of the difference between the two rows: 1.7
   points on AG News, 5.8 on IMDB and 4.3 on 20 Newsgroups. On authorship the work-clustered 95%
   interval of the difference is −2.1 to +5.2 points (VERIFIED). At 600 queries the IMDB and 20
   Newsgroups comparisons cannot resolve a gap of a few points (Decision 11).
2. **The full embedding is far ahead, and the repository already measures it.** The `hnsw` row
   indexes one whole-text 384-dim MiniLM embedding per document. Those vectors are unit-norm, so
   its L2 ranking is a cosine ranking. It agrees with brute-force cosine k-NN on 99.7–100% of
   predictions (VERIFIED). The table never says so. Authorship has no such row; added, it scores
   0.2470 against the histogram's 0.1083 and TF-IDF's 0.3720. Of the 26.4-point gap to TF-IDF,
   13.9 points therefore lie between the embedding and the colours *for the shipped documents
   projector*. That checkpoint's selection is noisy, and other checkpoints trained the same way
   score well above it (Evidence). The rest of the gap lies between MiniLM and TF-IDF, and between
   a nearest-neighbour vote and a trained logistic regression.
3. **Retrieval floors are high.** The repository's recall@k is "a same-class document appears in
   the top k", and its MRR is truncated at depth 10. On the committed cells, a uniformly random
   ranking of the references scores:

   | Dataset | MRR@10 | recall@5 |
   |---|---|---|
   | AG News | 0.4580 | 0.7629 |
   | IMDB | 0.6933 | 0.9693 |
   | 20 Newsgroups | 0.1320 | 0.2287 |

   (VERIFIED: closed form, and Monte Carlo through the repository's own metric code.) Colour on
   IMDB scores 0.7295 / 0.9767, barely above that floor. HNSW's IMDB recall@5 of 0.9500 sits below
   it. The review's 20 Newsgroups floor of 0.16 is the untruncated MRR.
4. **Every evaluated ranking is a re-rank of a cosine shortlist.** `ColorHistogramRetrievalCore`
   takes the 100 nearest references by approximate HNSW cosine similarity over the 4,096
   histogram bins. It re-ranks only those by the histogram distance with a stable sort, so
   distance ties keep their cosine order (`color_histogram_retrieval_core.py:54,79-96`).
   - `eval`, `eval_suite`, `rate_distortion`, `authorship`, the scaling sweep,
     `compare_objectives`, `ablate` and `visualize` all use it.
   - Only the corpus-search paths rank the whole corpus: `query`, `decode_image`, `compare` and
     `POST /query/palette`. `query` and `decode_image` use Earth-Mover distance; `compare` and the
     API use the configured distance.
   - No document mentions the shortlist (READ).
5. **The bits column is a constant, and it compares different units.**
   - `eval_suite.py:62` hard-codes `{"color": 12.0, "hnsw": 12288.0, "tfidf": None}`, and
     `authorship.py:52` hard-codes 12.0. The 12 is bits per *sentence* code; the 12,288 is bits per
     *document*.
   - Measured per reference document as a code list, colour takes 25.1 bits on AG News (2.1
     sentences on average), 180.5 on IMDB, 246.2 on 20 Newsgroups and about 78 on authorship
     paragraphs. Against the embedding's 12,288 bits that is about 490×, 68×, 50× and 157× smaller,
     not 1,024×.
   - The evaluation index keeps each document's code list, but it searches and compares a dense
     float64 histogram of 4,096 bins per document, plus a float32 copy in hnswlib (READ).
6. **The 12-bit code per document is tie-dominated.** It is the control that is exactly 1,024×
   smaller than the embedding per document. On AG News a query shares its code with a median of 24
   references, and 96% of queries tie at the fifth neighbour (84–96% across the three datasets).
   Over 50 reference orders, a top-five vote with order-dependent ties ranges 0.792–0.818 on AG
   News, 0.482–0.560 on IMDB and 0.128–0.175 on 20 Newsgroups (VERIFIED). A committed code row
   needs an order-free vote.
7. **The controls use the projectors on the input they were trained on.**
   - Both shipped projectors were trained with labels on whole-text embeddings (`train.py:248-250`),
     so the whole-text controls give them their training input. Only the histogram feeds them
     sentences.
   - The documents projector's checkpoint was selected on the k-NN validation accuracy of
     one-code-per-paragraph documents (`validation_accuracy_checkpoint_selector.py:41-44,58-61`).
     That is the `document_code` control's family of metric.
   - All 5,340 authorship reference paragraphs were in that projector's training set, and none of
     the test paragraphs were (VERIFIED).

   So the comparison may favour the controls. Whole-text truncation at 256 word-pieces, in
   turn, may favour the histogram. Neither effect is measured here.

This spec adds the control rows and chance floors to the two reports the README quotes. Both
reports regenerate from their committed commands:

- **`reports/eval_results.md`** gains two colour controls (`document_color`, `document_code`) and
  a `chance` row per dataset. The `hnsw` row is labelled as the full-embedding control.
- **`reports/documents_authorship.md`** gains the same two controls and an `hnsw` full-embedding
  row.
- **Both reports** replace the hard-coded bits column with the measured size of the representation
  each method compares per document. Both also name the shortlist and state each row's vote.

The README, `docs/design.md` and `docs/cli.md` are then reworded from the regenerated numbers. What
the colour code offers is described as size, not as a better representation, until a histogram row
beats its controls. The README also says that no quantizer of the embedding at the same size has
been compared.

At the committed budgets, no committed colour, TF-IDF or HNSW metric changes, and no model is
retrained. Decision 11 then raises the IMDB and 20 Newsgroups budgets as a separate, last
regeneration.

## User Stories

- As an evaluator reading the README, I want each colour result beside a simpler colour
  representation, the full embedding and chance, so that I can see what the colour histogram
  adds and what it costs.
- As an evaluator, I want the storage column to be measured in one unit across methods, so that a
  compression ratio is never a per-sentence code compared with a per-document vector.
- As an evaluator, I want to be told that colour rankings re-rank a cosine shortlist, so that "the
  perceptual distance" is not read as an exhaustive Earth-Mover search.
- As a reader of the authorship section, I want the gap to TF-IDF split by a full-embedding row,
  so that I can tell how much of it the colour bottleneck causes.
- As a maintainer, I want the controls and floors computed by the committed report commands, so
  that the README's numbers cannot drift from code nobody re-runs.

## Acceptance Criteria

### Chance floors

- [ ] Given reference labels, query labels and `k_values`, when `ChanceFloor.from_labels` runs,
  then it returns the exact expectations under uniformly random behaviour. Here C is the number of
  distinct reference labels, N the number of references, and n the number sharing the query's
  label.
  - **Accuracy:** the share of queries whose label occurs among the references, divided by C. On a
    test set whose labels all occur this is 1/C.
  - **Majority-class accuracy:** the share of queries whose label is the most frequent reference
    label, with ties going to the lowest label, as scikit-learn's `most_frequent` rule does.
  - **Recall@k:** the mean over queries of 1 − C(N − n, k) / C(N, k).
  - **MRR:** truncated at depth D = max(`k_values`), as `RetrievalEvaluateUseCase` truncates it.

  Each is computed with exact rationals and converted to `float` once. When N < k, the cut-off is
  N.
- [ ] Given every ordering of a five-reference set with labels {0, 0, 1, 1, 2}, when
  `RetrievalEvaluateUseCase` scores each ordering, then its averages over all 120 orderings equal
  the floor's MRR and recall@k to within 1e-12. Each ordering is served by a stub `Retriever` and
  scored by the real `SklearnMetricsCalculator`, with `k_values` [1, 3]. The use case's own search
  depth does the truncation. This pins the floor to the metric the reports actually compute.
- [ ] Given an `eval_suite` run, when the report is written, then every dataset has one `chance`
  row after its method rows. The row shows:
  - the accuracy floor;
  - `n/a` for macro-F1, distance, bits and seconds;
  - the MRR and recall@k floors when retrieval is reported.

  The report names each dataset's majority-class accuracy in the results note. Macro-F1 is
  `n/a`, because its expectation over random guesses is not computed.
- [ ] Given the committed cells, then the chance rows read:

  | Dataset | Accuracy | MRR | recall@1 / @5 / @10 |
  |---|---|---|---|
  | AG News | 0.2500 | 0.4580 | 0.2500 / 0.7629 / 0.9439 |
  | IMDB | 0.5000 | 0.6933 | 0.5000 / 0.9693 / 0.9991 |
  | 20 Newsgroups | 0.0500 | 0.1320 | 0.0505 / 0.2287 / 0.4061 |

  Majority-class accuracy is 0.2500, 0.5000 and 0.0533. These are the investigation's values at
  the committed budgets. At any other budget the regenerated report is authoritative.
- [ ] The authorship report's chance row is unchanged (`| chance | — | 0.0455 | — |`, 1/22 on a
  balanced test set).

### Document-level colour controls

- [ ] Given references and queries, when `document_color` evaluates, then:
  - each document's whole text is embedded once (`encode_batch`, the input the `hnsw` row uses);
  - it is mapped through the loaded projector to one Lab colour, stored as three float32;
  - every reference is ranked by Euclidean Lab distance, computed in float64, with no shortlist.
- [ ] Given the same inputs, when `document_code` evaluates, then:
  - the Lab colour is quantized to its palette code, and the code index is what is stored;
  - references are ranked by the Euclidean distance between the codebook's float64 palette
    colours.
- [ ] Given pairs of one-code documents on a real uniform-grid codebook, with codes spanning
  several lightness levels, when the `document_code` distance is compared with
  `WassersteinDistanceCalculator.compute_distance` between the matching one-hot `ColoredDocument`s,
  then they agree to within 1e-12.
- [ ] Given a query, when either control classifies it, then every reference within the k-th
  smallest distance votes (k = `--k-neighbors`, 5).
  - Distances within 1e-9 Lab units of the k-th count as tied, so equidistant palette colours vote
    together.
  - The most frequent label wins.
  - A tie between labels goes to the label with the smaller summed voter distance, summed with
    `math.fsum` so that the sum does not depend on order. A remaining tie goes to the lower label.

  The prediction therefore does not depend on reference order.
- [ ] Given references whose order is permuted, when either control classifies the same queries,
  then the predictions are identical. This includes two labels whose voter distances are the same
  multiset in different orders.
- [ ] `document_color` supports retrieval: every reference is ranked by distance, with ties in
  reference order. `document_code` is classification-only, and its retrieval cells read `n/a`.
  The report says why: references that share a code tie, so any single ranking is arbitrary, and
  scoring the expectation over tie orders is a follow-up.
- [ ] Both methods are available in `eval_suite` and `authorship`. They are in both commands'
  default `--methods`, and in `bin/generate`'s `eval-suite` stage. The `authorship` stage passes
  no `--methods`, so it picks up the defaults.
- [ ] The distance column reads `euclidean` for both controls. The report header explains that
  between one-colour documents this is the Earth-Mover distance.

### Full-embedding control

- [ ] Given the `eval_suite` report, then the `hnsw` row's distance column reads `cosine`. The
  header states that `hnsw` ranks the full 384-dim whole-text embedding by approximate cosine
  similarity (HNSW).
- [ ] Given the `authorship` report, then it has an `hnsw` row built by the existing
  `HNSWClassifier`, with the same k.
- [ ] Both reports state that the whole-text rows (`document_color`, `document_code`, `hnsw`) see
  at most 256 word-pieces of each document, while the colour histogram sees every sentence. The
  measured truncation shares are investigation evidence only (Evidence, Truncation). They are
  written as numbers in neither the reports nor the README.
- [ ] Both reports state that the projector was trained with labels on whole-text embeddings, so
  the whole-text controls use it as trained and only the colour histogram feeds it sentences.
  This may favour the controls, as truncation may favour the histogram.

### Votes

- [ ] Both report headers state each row's vote:
  - **Colour rows:** a majority of the five nearest after re-ranking, distance ties in cosine order,
    and a label tie going to the label met first.
  - **Controls:** the tie-inclusive rule above. Because documents that share a code tie,
    `document_code` often votes with more than five references. The reports state the rule; the
    counts (medians of 8–25 per dataset and 98 on authorship) are investigation evidence.
  - **`hnsw`:** a majority of the five nearest by approximate cosine similarity, a label tie going
    to the label met first.
  - **TF-IDF:** logistic regression over a 5,000-term vocabulary, not a vote.

### Bits per document

- [ ] Given a fitted classifier, when `EvaluateUseCase` scores it, then the result carries
  `representation_bits_per_document`, read from the classifier:
  - colour histogram: log2(bins) × the mean number of codes per reference document;
  - `document_color`: 96;
  - `document_code`: log2(bins), which is 12;
  - `hnsw`: dimension × 32, which is 12,288;
  - TF-IDF: none.
- [ ] Both reports' `bits/token` column is renamed `bits/doc` and shows that value, or `n/a`
  (`—` in the authorship report, as today).
  On the committed cells the colour row reads about 25.1 / 180.5 / 246.2 (AG News / IMDB / 20
  Newsgroups), and about 78 on authorship.
- [ ] `_BITS_PER_TOKEN` (`eval_suite.py:62`), `COLOR_BITS_PER_TOKEN` and `_bits_per_token`
  (`authorship.py:52,147-148`) are deleted. `EvaluationCell.bits_per_token` is deleted, and the
  suite's log payload reads the result's value instead.
- [ ] Both report headers define `bits/doc` as the size of the representation each method
  compares, not the evaluation index's memory. They also state that the colour index holds a
  dense 4,096-bin histogram per document.
- [ ] `eval`, `ablate`, `rate_distortion` and `compare_objectives` keep their bits-per-token
  output unchanged.

### Shortlist disclosure

- [ ] Given `--distance wasserstein`, when the `eval_suite` header is written, then its one
  ranking sentence says what it does: colour rows shortlist the 100 nearest references by cosine
  similarity over the histogram bins (approximate HNSW), then re-rank them by exact Earth-Mover
  distance over the colours each document uses, with ties kept in cosine order. For other
  distances the same sentence names the distance.
- [ ] The authorship header states that the colour row re-ranks the same kind of shortlist by the
  distance actually used.
- [ ] Both headers state that the control rows rank every reference, and the colour rows only
  their shortlist.

### Authorship report

- [ ] Given `--distance wasserstein`, when `authorship` builds the held-out colour classifier,
  then it uses the Wasserstein calculator. Today it always builds Jensen-Shannon
  (`authorship.py:67,113`).
  - The flag is typed `DistanceChoice`, and the calculator comes from `eval`'s existing factory.
  - The scaling sweep and its manifest stay on Jensen-Shannon whatever `--distance` says, and the
    prose states it.
- [ ] The fixed prose is corrected:
  - **Title.** It drops "training" ("evaluating and testing").
  - **Opening.** It stops saying "This report trains", because the command only loads a
    projector.
  - **TF-IDF.** It stops saying "TF-IDF keeps every word": TF-IDF is a 5,000-term vocabulary
    feeding logistic regression.
  - **Bits.** "12 bits/token" becomes "12 bits per sentence code".
  - **Votes.** The vote of each row is stated as in Votes.
- [ ] The prose states that the test set is 22 works, one per author, so differences of a few
  points between rows are within noise.
- [ ] The prose states the item 7 facts: the projector was trained on whole-paragraph
  embeddings, its checkpoint was selected on one-code-per-paragraph validation accuracy, and every
  reference paragraph was in its training set. It also states that the checkpoint's selection is
  noisy. The split between the full-embedding and colour rows is therefore a property of this
  checkpoint, not a measured cost of 12-bit colour.
- [ ] The t-SNE caption ("authors settle into colour neighbourhoods", `authorship.py:239-240`)
  describes the figure without claiming clusters.

### Committed numbers that must not move

These hold for the regeneration at the committed budgets (4000 / 600 / 600), before Decision 11's
budget change:

- [ ] Given the regenerated `reports/eval_results.md`, then every colour, TF-IDF and HNSW
  accuracy, macro-F1, MRR and recall@k equals the committed value. Only the bits column, the
  distance cell of the `hnsw` row, the new rows, the prose and the seconds column change.
- [ ] Given the regenerated `reports/documents_authorship.md`, then the colour row
  (0.1083 / 0.1061), TF-IDF row (0.3720 / 0.3467), chance row and scaling table equal the
  committed values. The scaling manifest is not rewritten.

### README and docs

- [ ] The five sentences are replaced. Each replacement is written from the regenerated reports,
  and the wording below is intent, not text:

  | README | Today | Replacement says |
  |---|---|---|
  | 8–10, tagline | "that distribution still classifies, retrieves, and reads as an image — at 1024:1 compression" | colours can be classified, searched and printed as an image, and per sentence code this is exactly 1024:1. What the colour code offers is size: on the tasks measured, with projectors trained on whole texts, one colour per document is not distinguishable from the histogram, both trail the full embedding, and no quantizer of the embedding at the same size has been compared |
  | 17–19 | "compared by perceptual Earth-Mover distance in Lab space rather than by cosine similarity in 384 dimensions" | evaluation shortlists by cosine over the histogram bins and re-ranks by the histogram distance: exact Earth-Mover in the main table, Jensen-Shannon for authorship. The corpus-search commands and the API rank the whole corpus |
  | 46–47 | "while storing 1,024× less per token" | the measured bits per document: about 25 bits on AG News as a code list, about 490× smaller than the embedding. One code per document is exactly 1,024× smaller and scores as measured. The evaluation index holds dense histograms, so this implementation does not realise the saving in memory |
  | 47–50 | MRR 0.85 / recall@5 0.93 "scored on its own ranking", no floor | the same numbers beside the random-ranking floor (0.46 / 0.76 on AG News). Retrieval is a re-rank of the shortlist. Recall@5 on two-class IMDB is uninformative, because random ranking scores 0.97 |
  | 80–81 | "against 37.2% for full-lexical TF-IDF. That gap is what 12 bits per sentence costs." | the 10.8% row is Jensen-Shannon through the shortlist, against 5,000-term TF-IDF with logistic regression. The full-embedding and one-colour rows split the gap for the shipped projector checkpoint, whose selection is noisy. Part of the gap is the embedding model and the classifier, and the rest is a property of this checkpoint, not a measured cost of 12-bit colour |

- [ ] The sentences that make the same claims are reworded with them:
  - **README:30–32, the results preamble.**
    - It says "every number in this section".
    - It names five methods, the shortlist and the chance rows.
  - **README:52–56.** IMDB and 20 Newsgroups are set against their chance rows, and Decision
    10's rule decides each verdict from the final report. Today IMDB is not distinguishable from
    50% at 600 queries, and 20 Newsgroups is 3.3–3.6× chance against the majority-class and
    uniform rates. At 4,000 queries IMDB's verdict may change, so the README is written from the
    final report, not from this sentence.
  - **README:58–62.**
    - It quotes only the held-out ρ = −0.3811 from `reports/structure_objective.md`.
    - "real structure survives the 12-bit color" becomes "survives the projection to Lab", because
      ρ is measured on continuous Lab.
    - README:343, under Reproducing, keeps "Training prints … −0.3904" as what `train` prints
      (Decision 9).
  - **README:83–85.** It says that the scaling table covers only the colour histogram row.
  - **The "Measured against the article" rows at README:126, 128 and 129.** "the space holds" is
    false for the evaluated index.
  - **The first Limitations bullet at README:135–136.**
  - **A new Limitations bullet.** The authorship colour rows depend on one projector checkpoint
    whose selection is noisy, and retraining it is a recorded follow-up.
  - **README:158, the Gallery sentence.** It describes the figure without claiming author
    clusters.
  - **`docs/design.md`.**
    - Lines 5–8, 13–15, 97–100, 116–119, 121–125, 140–145, 166 and 182–184.
    - Lines 160–165: the held-out ρ, keeping the `reports/structure_objective.md` citation.
    - Lines 42–43: the `Classifier` and `Retriever` rows gain `document_color_classifier` and
      `document_color_retriever`.
  - **`docs/cli.md`.** Lines 145–148 (retrieval floors), 150–168 (`eval_suite` methods, shortlist,
    chance rows and budgets) and 272–292 (`authorship` methods and `--distance`).
- [ ] The README and `docs/design.md` state item 7's confounds: the projectors were trained on
  whole-text embeddings, the documents checkpoint was selected on one-code-per-paragraph accuracy,
  and the authorship references were in its training set. They also say that truncation cuts the
  other way.
- [ ] Wherever the README sets the one-code row beside the histogram, it says that the two
  rows use different votes.
- [ ] The README never calls two rows equal, "level" or "as well as" each other. Decision 10
  sets the wording:
  - **Not distinguishable.** A difference smaller than 2·√(SE₁² + SE₂²), computed from the two
    rows' accuracies and the test size in the committed report, is "not distinguishable at this
    test size".
  - **Authorship.** Its differences are "within the noise of a 22-work test set", with no binomial
    margin.
- [ ] The README table has, for each dataset, rows in this order:

  | Row | Method |
  |---|---|
  | Color histogram | `color` |
  | One color per document | `document_color` |
  | One code per document | `document_code` |
  | TF-IDF | `tfidf` |
  | Full embedding (HNSW) | `hnsw` |
  | Chance | `chance` |

  Its columns are accuracy, macro-F1, bits/doc, MRR and recall@5. Every cell equals the
  regenerated report.
- [ ] `tests/colors_of_meaning/shared/test_docs_claims_consistency.py` gains guards. Each one
  normalises whitespace and reads only README.MD, `docs/design.md` and `docs/cli.md`:
  - README must not contain "rather than by cosine similarity", "less per token", "12 bits per
    sentence costs" or "full-lexical";
  - `docs/design.md` must not contain "matched bit budgets";
  - all three must contain "shortlist".
- [ ] The ROADMAP gains a `044` entry after `043`'s.

### Gate

- [ ] Every commit passes the full `tox` gate at 100% coverage. Each new public method has a
  test named `test_should_…_when_…` with one logical assertion.

## Hexagonal Layer Impact

### Domain Layer (`src/colors_of_meaning/domain/`)

- New `model/chance_floor.py`: a frozen `ChanceFloor` value object (`accuracy`,
  `majority_class_accuracy`, `mrr`, `recall_at_k`) with `from_labels(reference_labels,
  query_labels, k_values)`. It uses only `fractions`, `math.comb` and `collections.Counter`.
- `service/classifier.py`: `Classifier` gains a non-abstract
  `representation_bits_per_document() -> Optional[float]` that returns `None`.
  `DistanceCalculator.compute_distance_matrix` is the precedent for a default on a port.
- `model/evaluation_result.py`: `EvaluationResult` gains
  `representation_bits_per_document: Optional[float] = None`, validated non-negative.
- `model/authorship_report.py`: `AuthorshipHeldOut.bits_per_token` becomes
  `representation_bits_per_document`.

### Application Layer (`src/colors_of_meaning/application/`)

- `EvaluateUseCase.execute` attaches the classifier's representation bits to its result.
- New `use_case/chance_floor_use_case.py`. `ChanceFloorUseCase(dataset_repository)` loads the
  train and test samples exactly as `EvaluateUseCase` does (same `max_samples` and seed), builds
  a `ChanceFloor`, and logs it with a correlation id.
- `EvaluationSuiteUseCase` stops forwarding `bits_per_token`. `EvaluationCell` loses the field,
  and the log payload reads the result's value.
- `AuthorshipReportUseCase.execute` drops its `bits_per_token` mapping and reads each method's
  bits from its result.

### Infrastructure Layer (`src/colors_of_meaning/infrastructure/`)

- New `evaluation/document_color_retrieval_core.py`, with `DocumentColorClassifier` and
  `DocumentColorRetriever` beside it, following the spec-025 shared-core pattern:
  - a whole-text embedding feeds the injected `ColorMapper`, which yields a Lab colour stored as
    float32, or, given a `ColorCodebook`, a code index whose float64 palette colour is used;
  - brute-force Euclidean search, in chunks;
  - the tie-inclusive vote;
  - representation bits of 96 or log2(bins).
- `ColorHistogramClassifier` reports log2(bins) × the mean codes per reference document.
  `HNSWClassifier` reports dimension × 32. TF-IDF inherits `None`.

### Interface Layer (`src/colors_of_meaning/interface/`)

- `cli/eval_suite.py`:
  - the two new methods;
  - the distance column (`euclidean`, `cosine`);
  - the `bits/doc` column;
  - one chance row per dataset, through `ChanceFloorUseCase`;
  - the rewritten header;
  - `DEFAULT_METHODS` becomes `color document_color document_code tfidf hnsw`.
- `cli/authorship.py`:
  - the two new methods and `hnsw`;
  - a `DistanceChoice` flag honoured through `eval._create_distance_calculator` for the held-out
    colour row;
  - the `bits/doc` column;
  - the corrected prose;
  - the default `--methods` becomes `color document_color document_code tfidf hnsw`.

### Shared Layer (`src/colors_of_meaning/shared/`)

No change.

### Outside `src/`

- `bin/generate`: the `eval-suite` stage's `--methods` list and, under Decision 11, its
  `--budgets`.
- `reports/eval_results.md` and `reports/documents_authorship.md`: regenerated.
- README.MD, `docs/design.md`, `docs/cli.md` and `.specs/ROADMAP.md`.

## API Contracts

None. The HTTP API is unchanged.

## CLI Impact

| Command | Change |
|---|---|
| `eval_suite` | new `--methods` values `document_color` and `document_code`, which are now in the defaults; one `chance` row per dataset; `bits/doc` column; distance column `euclidean` / `cosine` for the controls and `hnsw` |
| `authorship` | new `--methods` values `document_color`, `document_code` and `hnsw`, which are now in the defaults; `--distance` honoured for the held-out colour row and typed `wasserstein`, `sinkhorn` or `jensen_shannon`; `bits/doc` column |
| `eval`, `ablate`, `rate_distortion`, `compare_objectives` | none |

All timings below are estimates from the investigation's timings; the regeneration measures them.

| Report | Today | With the controls | Notes |
|---|---|---|---|
| `eval_suite` | about 40 min | about 50 min | Each control embeds every document whole once per task, and `document_color` also runs retrieval |
| `eval_suite`, Decision 11's 4,000-document IMDB and 20 Newsgroups cells | — | roughly 2–3 hours longer (INFERRED) | |
| `authorship` | about 17 min | about 30 min | Three whole-paragraph embedding passes |

## Dependency Injection

The CLIs compose their adapters in factory closures, as today. The new classifier, retriever and
use case receive every dependency through their constructors: the embedding adapter, the
`ColorMapper` port, an optional `ColorCodebook`, and a `DatasetRepository`. The API's Lagom
container is untouched.

## Observability

`ChanceFloorUseCase` logs `Computed chance floor` with a `correlation_id`. The payload carries the
dataset class, reference and query counts, accuracy, majority-class accuracy, MRR and recall@k.
The suite's per-cell log reports `representation_bits_per_document` in place of
`bits_per_token`. No metrics or tracing exist, and none are added.

## Evidence from the investigation

Gathered on 2026-12-15 and 2026-12-16 on the development VM at `9392127`, with the locked
environment (numpy 2.4.6, scipy 1.17.1, POT 0.9.7.post1, torch 2.12.1+cpu, sentence-transformers
6.3.0, hnswlib 0.8.0). The repository was read-only throughout. Scripts and JSON are under
`/tmp/claude-1000/s/357483404498/scratchpad/spec044/`:
- `measure-eval/own/`
- `measure-authorship/`
- `maps/eval/work/`
- `maps/authorship/verify/`
- `maps/claims/`
- `review/`
- `final_rule/` (the vote rule as specified here)

**The committed cells reproduce.** The repository's own `EvaluationSuiteUseCase` and `eval_suite`
factories were run with only the sentence-embedding adapter swapped for a bitwise cache. All 36
colour and HNSW values in `reports/eval_results.md` reproduced to four decimals. The authorship
CLI, run with `bin/generate`'s arguments, reproduced `reports/documents_authorship.md`. The only
difference was its library-version line (scikit-learn 1.9.1 against 1.9.0) (VERIFIED).

**The samples.** A budget of N means N references (train) and N queries (test), stratified with
seed 42:
- AG News: 4,000 / 4,000, 1,000 per class;
- IMDB: 600 / 600;
- 20 Newsgroups: 600 / 600, 20–32 per class.

No query text appears among the references. Authorship holds out one whole work per author:
5,340 reference and 1,320 test paragraphs, 22 works × 60 (VERIFIED).

**Controls on the committed `eval_suite` cells** (accuracy / MRR@10 / recall@5, k = 5, VERIFIED):

| Row | AG News | IMDB | 20 Newsgroups |
|---|---|---|---|
| Colour histogram, shortlist + exact EMD (committed) | 0.8157 / 0.8466 / 0.9343 | 0.5333 / 0.7295 / 0.9767 | 0.1783 / 0.2690 / 0.4483 |
| Same, EMD ties broken at random (mean ± sd) | 0.8150 ± 0.0018 | — | — |
| Exact EMD against every reference | 0.8185 | 0.5500 | 0.1650 |
| One Lab colour per document, this spec's vote | 0.8175 | 0.5267 | 0.1633 |
| One Lab colour per document, retrieval | — / 0.8446 / 0.9287 | — / 0.7326 / 0.9683 | — / 0.2560 / 0.4333 |
| One code per document, this spec's vote | 0.8157 | 0.5383 | 0.1450 |
| One code per document, top-five vote over 50 reference orders | 0.792–0.818 | 0.482–0.560 | 0.128–0.175 |
| One code per document through the cosine shortlist | 0.786 | 0.5533 | 0.1617 |
| Full embedding, `hnsw` (committed) | 0.8890 / 0.9046 / 0.9657 | 0.6417 / 0.7566 / 0.9500 | 0.5867 / 0.6363 / 0.8050 |
| Full embedding, brute-force cosine | 0.8892 / 0.9050 / — | 0.6450 / 0.7568 / — | 0.5867 / 0.6365 / — |
| Chance (uniform labels; random ranking) | 0.2500 / 0.4580 / 0.7629 | 0.5000 / 0.6933 / 0.9693 | 0.0500 / 0.1320 / 0.2287 |

- **This spec's vote.** The rows marked so were measured with the vote as specified:
  - tie-inclusive at 1e-9;
  - label sums by `math.fsum`;
  - Lab stored as float32;
  - palette colours in float64.

  Their predictions were identical under a reference permutation (`final_rule/final_rule.json`).
- **What moved the code row.**
  - On AG News the code row reads 0.8165 without the tie tolerance and 0.8157 with it; float32
    palette storage would have given 0.8180.
  - Under the tolerance, the summed-distance label-tie rule moves IMDB from 0.5517 to 0.5383 and
    20 Newsgroups from 0.1567 to 0.1450, against the first-seen rule the investigation first used.
    That rule's original IMDB value, 0.5550, also lacked the tolerance.
- **Voters per query.** For `document_code`, the median is 25 on AG News, 10 on IMDB, 8 on 20
  Newsgroups and 98 on authorship. For `document_color` it is 5 everywhere.
- **Ties in the histogram row.**
  - 58.6% of AG News queries have an EMD tie at the fifth neighbour inside the shortlist, because
    54.8% of AG News references use a single colour.
  - The committed values keep cosine order within ties. Accuracy is within 0.1 points of the
    random-tie mean, while MRR and hit@1 sit above all 50 random tie orders.
  - This spec discloses the rule and does not change the histogram row's vote.
- **Why the controls get their own adapter.** Routing the code control through the existing core
  is wrong. Cosine between one-hot histograms is 1 or 0, so 66–95% of the 100 shortlist slots hold
  a document with a different code, in arbitrary order.
- **AG News projector overlap.**
  - The AG News projector was trained on 400 whole-document embeddings, all of them inside the
    4,000 references and none among the queries.
  - Removing them leaves the one-colour control at 0.8168, against 0.8172 ± 0.0012 when 400 random
    non-training references are removed instead. That is no effect beyond the spread.
- **Comparison margins.** Two standard errors of the difference between the histogram and a
  control are 1.7 points on AG News, 5.8 on IMDB and 4.2–4.3 on 20 Newsgroups at the committed
  budgets. At 4,000 queries they would be about 2.2 on IMDB and 1.6–1.7 on 20 Newsgroups.

**Controls on the committed authorship split** (accuracy / macro-F1, k = 5, VERIFIED):

| Row | Accuracy | Macro-F1 |
|---|---|---|
| Colour histogram, shortlist + Jensen-Shannon (committed) | 0.1083 | 0.1061 |
| Histogram, exact EMD against every reference | 0.1114 | — |
| One Lab colour per paragraph, this spec's vote | 0.1220 | 0.1200 |
| One code per paragraph, this spec's vote | 0.1470 | 0.1352 |
| One code per paragraph, reference-order ties (the review's method) | 0.1129 | 0.1098 |
| Full embedding, repository `HNSWClassifier` | 0.2470 | 0.2373 |
| Full embedding, brute-force cosine | 0.2432 | 0.2340 |
| Full embedding + logistic regression (not added; see Out of Scope) | 0.3318 | 0.3097 |
| TF-IDF + logistic regression (committed) | 0.3720 | 0.3467 |
| Chance | 0.0455 | — |

- **Intervals.** Author-clustered 95% bootstrap intervals of the differences from the histogram:
  - one colour: +1.4 points, −2.1 to +5.2;
  - one code: +3.9 points, −0.9 to +8.8.

  Both span zero.
- **The shortlist.** The 100-candidate shortlist holds only 47.7% of the true exact-EMD top five
  here. Removing it changes accuracy by about half a point or less: +0.15 under Jensen-Shannon and
  +0.53 under exact EMD.
- **Training overlap.** All 5,340 cap-60 reference paragraphs lie inside the shipped projector's
  cap-300 training split, which has 25,452 paragraphs. None of the 1,320 test paragraphs do
  (`review/verifier/overlap.py`).

**Chance floors.** The closed forms above were checked by Monte Carlo through
`SklearnMetricsCalculator`: 0.4583 on AG News (20 trials), and 0.6942 and 0.1314 on IMDB and 20
Newsgroups (100 trials each). Exhaustively averaging the full five-reference orderings without
truncation gives MRR 0.5800, against 0.5333 truncated at depth 3. The test therefore has to
truncate, as the use case does. Accuracy floors were checked against scikit-learn's
`DummyClassifier` documentation:
- `uniform` gives 1/C in expectation;
- `most_frequent` gives 0.0533 on 20 Newsgroups (label 3; ties go to the lowest label);
- `stratified` gives 0.0505.

IMDB's 53.33% is 320 of 600, a two-sided binomial p of 0.11 against 50%.

**Storage.** Mean sentences ("tokens") per reference document, with the repository's splitter:

| Dataset | Sentences | Bits as a code list | Smaller than 12,288 bits by |
|---|---|---|---|
| AG News | 2.095 | 25.1 | 489× |
| IMDB | 15.04 | 180.5 | 68× |
| 20 Newsgroups | 20.52 | 246.2 | 50× |
| Authorship | 6.51 | 78.1 | 157× |

Besides the code list, the index stores a float64[4096] histogram (262,144 bits) and a
float32[4096] hnswlib vector (131,072 bits) per document (READ).

**Truncation.** `all-MiniLM-L6-v2` has `max_seq_length` 256, and whole-text embeddings are cut
there. That affects:
- 46% of IMDB and 24% of 20 Newsgroups references;
- 0.1% of AG News references;
- 14–15% of authorship paragraphs.

Sentences are almost never cut. On authorship, a truncation-free mean of windowed embeddings
moves the full-embedding row by −1.1 points (interval −2.7 to +0.9). A mean of sentence
embeddings gives the one-colour row 0.1265 against 0.1212 under the earlier first-seen label rule
(VERIFIED).

**Runtime.** Committed classification seconds are 725 / 162 / 156 for colour and 63 / 26 / 19 for
HNSW. One whole-text embedding pass over a cell's references and queries took 95 s on AG News,
38 s on IMDB and 30 s on 20 Newsgroups at four threads. The 3-d brute-force search takes 1–7 s
(VERIFIED). Chance floors take seconds.

**Facts recorded for the follow-ups, not acted on here** (VERIFIED unless marked):
- **Training cap.** The shipped documents projector was trained at cap 300, not 60. Rebuilding
  `train.py`'s selector at cap 300 scores the shipped weights 0.1667, the value recorded in commit
  `27a36df`. `bin/generate` would retrain it at cap 60.
- **The selector.** It scores 300 references and 150 validation paragraphs over 92 distinct codes.
  Re-ordering the references moves its score from 0.073 to 0.173.
- **The sweep's checkpoints.** On the sweep's own 24 checkpoints, one colour per paragraph beats
  the histogram at every cap: 0.177 / 0.219 / 0.275 against 0.127 / 0.141 / 0.183. At cap 300 the
  one-colour row ranges 0.227–0.305 over 8 seeds, above the shipped checkpoint's 0.1220. Those
  checkpoints are git-ignored, and one was overwritten, so this is not regenerable without the
  sweep.
- **Sweep runtime.** The 24-training sweep took about 10.8 h serial at its last run (INFERRED from
  checkpoint mtimes). The README and `bin/generate` say about 7 h.
- **Retraining.** Retraining the AG News projector reproduces every tensor bit-identically and
  prints −0.3904. The structured projector drifts by up to 2.5e-7. The documents projector was not
  retrained.
- **ρ.** `train`'s −0.3904 is in-sample: 256 training embeddings, the best of 100 checkpoints
  selected on the same slice, on continuous Lab. The held-out value for the same file is −0.3811
  (`reports/structure_objective.md`).

## Verification of the implementation

The implementation was verified on the development VM on 2026-12-16, with the tox environment
from `uv.lock`:

- **Gate after every commit.** Each commit's tree was checked out into a clean worktree, without
  `artifacts/` and `documents/` as in CI, and passed a full `tox -r` at 100% coverage with every
  static gate green and semgrep at 0 findings: 2,128, 2,190, 2,258, 2,258, 2,258 and 2,263
  passed, 4 skipped each, against 2,046 on `main`.
- **Tests that can fail.** Nine runtime mutants of commit 1's code were each caught by at least
  one test: guessing the lowest label instead of the most frequent, unweighted query labels, an
  unstable reference sort, raw mapper colours instead of palette colours, the nearest voter
  instead of the summed distance, the first k references instead of every tied one, the
  first-seen label on a tie, a constant 12 bits for the histogram, and the median code count
  instead of the mean. All five docs guards fail on `main`'s README.MD, `docs/design.md` and
  `docs/cli.md`.
- **Must not move.** At the committed 4000 / 600 / 600 budgets, `./bin/generate --only
  eval-suite` took 1,288 s and `--only authorship` 479 s, run one after the other; the committed
  authorship report is a 417 s rerun after the review below narrowed one sentence. A script
  compared them with copies taken before the change: all nine colour, TF-IDF and HNSW rows of
  `eval_results.md` kept every accuracy, macro-F1, MRR and recall@k; the authorship colour,
  TF-IDF and chance rows kept their accuracy and macro-F1, and the scaling table was unchanged; and
  `reports/data/authorship_scaling.json` was not rewritten. No figure changed. The authorship
  colour row's size cell now reads 78.1 bits/doc where it read 12 bits/token, and the report's
  provenance line reads the locked scikit-learn 1.9.1.
- **Measured controls.** At those budgets the control rows equal the Evidence values to four
  decimals: `document_color` 0.8175, 0.5267, 0.1633 and 0.1220, and `document_code` 0.8157,
  0.5383, 0.1450 and 0.1470 on AG News, IMDB, 20 Newsgroups and authorship. The chance rows equal
  the table in finding 3, and the colour bits per document read 25.1, 180.5, 246.2 and 78.1.
- **4,000 documents (Decision 11).** The raised `eval-suite` stage took 3,898 s. Every AG News
  metric cell, its chance row included, kept its value (only the seconds column moved), and the
  IMDB and 20 Newsgroups chance rows match an independent recomputation from the sampled labels.
  One colour per document scores +0.18, +0.62 and −1.66 points against the histogram on AG News,
  IMDB and 20 Newsgroups, inside margins of 1.73, 2.23 and 1.74, so it is not distinguishable on
  any dataset. One code per document is not distinguishable on AG News and 20 Newsgroups, and is
  2.78 points above the histogram on IMDB against a margin of 2.22. IMDB's colour rows now sit
  3.95 to 6.73 points above the 50% chance rate, each beyond its margin.
- **README.** A script parsed the README table and the final `eval_results.md`; all 90 cells
  agree after rounding, in the SPEC's row order. Every "not distinguishable" claim was recomputed
  from the report's accuracies and test sizes.
- **Reviews.** Adversarial reviews ran after each code commit and over the docs, each finding
  re-checked by a second agent that tried to refute it:
  - commit 1: 14 findings from three reviewers, some overlapping, all about tests that could not
    fail or names without a `when` clause, fixed before the mutants above were run;
  - commits 2 and 3: control prose printed when no control ran, a hard-coded 4,096 / 12 in the
    prose, "one per author" not derived from the split, a t-SNE caption that described each
    book's leading paragraphs and a colour per author when the figure is a seeded sample of up to
    2,000 training paragraphs in a ten-colour palette, no test that each chance row comes from its
    own dataset, and 29 test names without a `when` clause; a second pass found seven more
    (an empty "()", the ranking chance definition without retrieval, the t-SNE caption's cap,
    missing Reproduce flags, plurals, a "12-bit colour" claim with no code row, and `:g` code
    bits). All were fixed.
  - the docs: five lenses (numbers, mechanisms, report prose, this SPEC's checklist, overclaim)
    confirmed nine defects, all fixed. `train`'s −0.3904 was described as a validation figure,
    when it is in-sample. `docs/design.md` said both controls were not distinguishable from the
    histogram, when one code per document is above it on IMDB. The retrieval sentence implied
    every row re-ranks the shortlist. The tagline's null result holds in classification but not
    at every retrieval cut-off. One 20 Newsgroups sentence set the code row beside the histogram
    without the different-votes note. The Gallery caption misdescribed the t-SNE palette.
    `docs/cli.md` defined MRR without its truncation. `docs/design.md`'s Metrics paragraph put a
    chance floor beside every retrieval metric, when only `eval_suite` reports one. The ROADMAP
    entry overclaimed.
  - The docs review also found that the authorship sentence this SPEC asks for ("a property of
    this checkpoint, not a measured cost of 12-bit colour") overstates. The sweep scores every
    checkpoint on the same references and test set, and its eight checkpoints trained at the
    shipped projector's 300-paragraph cap average 0.183 for the histogram, 6.4 points below the
    full embedding, so about half of the 13.9-point split is not this checkpoint's. The report
    now says the split is "measured for this checkpoint only, not as a general cost of 12-bit
    colour", and the README gives the sweep's figure.
  - A second pass over those fixes, the commit messages and this section found that the first
    README fix had compared the shipped checkpoint with the sweep's cap-60 checkpoints instead of
    its cap-300 ones, that the ROADMAP still overclaimed its scope, and a dozen wording errors in
    the commit messages and this section, among them the margin range and the count above. All
    were fixed.
  - Declined: stating in `eval_results.md` that the projector was trained on AG News, which the
    README states and which would cost a 65-minute regeneration for one clause; and changing the
    article table's "Partial" verdict on "Competitive accuracy with dramatically less space" to
    "Not met", a judgment call whose cell already states the unrealised saving and the accuracy
    gap.
- **Not yet verified.** The GitHub Actions run on the pushed branch.

## Out of Scope (recorded follow-ups)

- **Exhaustive search for the colour histogram.** Brute-force exact EMD over every reference
  scores 0.8185 on AG News against the shortlist's 0.8157. That changes every committed colour
  number, so it is its own spec; this spec discloses the shortlist. The same applies to a
  "cosine over colour bins" row isolating what EMD adds (the review measured 80.5% on AG News).
- **A tie-robust vote for the histogram row.** Its committed value keeps cosine order within ties
  and sits within 0.1 points of the random-tie mean.
- **Expected retrieval for `document_code` over tie orders.** It needs a scoring path outside the
  single-ranking `Retriever` port.
- **A matched-size quantizer of the embedding**, for example a 4,096-centroid k-means code of the
  384-dim vector, scored on task accuracy. Until it exists, no claim says the colour code is the
  better 12-bit code.
- **The documents projector.**
  - Its training cap, its noisy selector, and the `bin/generate` retrain cap (60 against the
    shipped 300) remain, along with the sweep-cost claim (about 7 h against a measured 10.8 h).
  - Per-cap control rows in the scaling manifest need a manifest schema change and a
    `--refresh-scaling` run.
  - Retraining with the sweep's full-split selector moves the authorship headline, so it is the
    user's call in a separate spec.
- **An embedding + logistic-regression authorship row (0.3318).** It would split the TF-IDF gap
  into representation and classifier. The review asked for full-embedding k-NN only; this spec
  names the classifier difference in prose.
- **Storing codes compactly in the evaluation index**, so that the measured saving is realised in
  memory. The cosine shortlist needs dense vectors.
- **The remaining review finding 12 items**, apart from ρ (Decision 9):
  - the "bit-identical weights" scope;
  - `reports/austen_pride.txt` and the `data/*.txt` inputs that do not exist;
  - the "pre-registered rule decided which one ships" wording and its generator text in
    `compare_objectives.py`;
  - the PQ baseline's fit size and its non-comparable distortion;
  - the "today's objective" label.
- **Review finding 5 (the interpretability axes).** This includes the README article-table row
  127 and `docs/design.md`:177–180. Hue is scored against the IMDB sentiment label; that is fix #4.
- **Smaller items:**
  - `eval` gaining the control methods, and the CLIs' duplicated distance factories (fix #7);
  - `eval_suite`'s seconds column excluding retrieval;
  - `ablate` counting a 1,024-colour grid as 12 bits (review finding 10).
- **`.claude/CLAUDE.md`.** Its "Evaluation Baselines (AG News)" table quotes TF-IDF 90.63% and
  HNSW 91.99%, which match no committed report. That file is the user's and changes only with
  their approval.

## Decisions

The user approved this spec on 2026-12-16 with every recommendation below, including Decision
11's budget raise. Each item gives the recommendation first.

1. **The controls embed the whole text (recommended), not a mean of sentence embeddings.** It is
   the review's control, the projector's training input, and what `hnsw`, the interpretability
   report and the compass already use. MiniLM truncates it at 256 word-pieces; both reports say
   so. On authorship the sentence-mean variant moved the one-colour row by +0.5 points, inside
   noise.
2. **A tie-inclusive, order-free vote for the new controls (recommended).**
   - Distances within 1e-9 Lab units of the k-th count as tied. Label ties go to the smaller
     `fsum` of voter distances, then the lower label.
   - The alternatives:
     - the existing top-five vote with order-dependent ties, which swings the code row by up to
       about 8 points with the reference order;
     - a Monte Carlo mean over tie orders, which is seeded but is a draw rather than a rule.
   - Its cost is that `document_code` effectively votes over many more than five references. The
     reports say so.
   - `document_code` is classification-only, because any single ranking within a code is
     arbitrary.
3. **The existing `hnsw` row is the full-embedding control (recommended).** It is relabelled in
   `eval_suite` and added to `authorship`, and no brute-force variant is added. It is approximate,
   but within 0.4 points of brute force: at most 0.33 on the `eval_suite` cells and 0.38 on
   authorship. It agrees on 99.7–100% of predictions on the `eval_suite` cells.
4. **Chance floors are exact expectations (recommended).**
   - Accuracy is the share of queries whose label occurs among the references, over C. The
     majority-class rate is named in the results note.
   - Macro-F1 is `n/a`, because its expectation over random guesses is not computed.
   - MRR and recall@k use the reports' own truncation.
   - `DummyClassifier` and a random retriever were rejected: each gives a single draw, not the
     expectation, and `DummyClassifier` has no ranking.
5. **`bits/doc` is the representation size (recommended), measured from the fitted classifier.**
   The header states the dense index separately. The alternative, an index-memory column, would
   make colour 393,216 bits against HNSW's 12,288. That is true of this implementation and not of
   the method. The headers and the README state that the colour index holds a dense 4,096-bin
   histogram per document; the 393,216-bit figure stays investigation evidence and is written in
   neither.
6. **Disclose the shortlist and keep it (recommended).** Removing it is a follow-up that moves
   every colour number.
7. **Authorship stays on Jensen-Shannon, and `--distance` is honoured for the held-out colour row
   (recommended).**
   - Switching the committed stage to EMD would move the 10.8% headline (to 0.1061 through the
     shortlist) and split it from the Jensen-Shannon scaling sweep.
   - The sweep stays on Jensen-Shannon whatever the flag says, and the prose states it.
8. **No retraining (recommended).** The documents projector's cap and selector are a separate
   spec (Out of Scope), because changing them moves the authorship headline.
9. **Fold in only the ρ sourcing from review finding 12 (recommended).**
   - The Results section quotes only the held-out −0.3811, which the Limitations already quote.
   - Its preamble is scoped to "every number in this section".
   - −0.3904 stays only under Reproducing, as what `train` prints.
   - `docs/design.md`:160–165 follows the README.
   - The other finding 12 items are recorded above.
10. **Comparisons use the difference between two rows (recommended).**
    - A gap smaller than 2·√(SE₁² + SE₂²) is "not distinguishable at this test size". That
      margin is computable from the committed report alone, and it is conservative for rows scored
      on the same queries.
    - Authorship gaps are "within the noise of a 22-work test set".
    - The README never claims two rows are equal.
    - The alternative, a paired test such as McNemar, needs per-query predictions that no committed
      report keeps.
11. **Raise the IMDB and 20 Newsgroups `eval_suite` budgets to 4,000 (recommended), as a separate
    last regeneration.**
    - Spec 043 deferred this raise to fix #3 (043 Out of Scope; its Decision 3).
    - At 600 queries a control and the histogram must differ by about 4–6 points to be told
      apart. At 4,000 the margin is about 1.6–2.2 points, the same footing as AG News.
    - The must-not-move check runs first at 4000 / 600 / 600.
    - The raise then changes `bin/generate`, the README and `docs/cli.md` commands, and every IMDB
      and 20 Newsgroups row.
    - It adds roughly 2–3 hours to the stage (INFERRED).
    - The alternative is to keep 600 / 600 and state in the README that those comparisons are
      unresolved at this size.
12. **Branch `044-control-rows-and-chance-floors` from `main` after approval.** Commit in the
    PLAN's six commits, gating each tree with `tox`, and open a PR without attribution lines.
