# What each color axis carries

The structured mapper is trained toward three targets: unsupervised semantic clusters (hue), the
sentiment label (lightness) and a placeholder concreteness list (chroma). This report scores each
axis on held-out documents: lightness against the sentiment label it was trained toward, chroma
against published concreteness norms instead of the placeholder, and hue against gold topic labels
it never sees. Each score sits beside an untrained null, a label-free reference and what the full
embedding holds about the same signal.

Signals: sentiment is the IMDB binary label; concreteness is the mean Glasgow concreteness of a
review's words found in the norms, rescaled from 1-7 to 1-5, and 3.0 when none is found; the
placeholder is the 65-word list the shipped projector was trained toward; length is the count of
whitespace-separated tokens; topic is the gold class of an AG News or 20 Newsgroups test document.
The embedding reads at most the first 256 word-pieces of a document, while the concreteness and
length signals score all of it.

Statistics: hue is scored by adjusted mutual information (AMI) between the signal and
16 equal hue bins; lightness and chroma by the point-biserial correlation for a
binary signal and Spearman's rho for a continuous one. Intervals come from
1000 paired bootstrap resamples of the test documents; each bound is the
percentile minus the bootstrap bias (bootstrap mean minus full-sample estimate).

Untrained null: the same statistic for 50 untrained networks of the structured
architecture (seeds 0-49); the table gives the 97.5th percentile of their
absolute scores.
Label-free reference: PCA with three components fitted on the training split's embeddings, each
component standardised by its training SD (L = 50 + 12.5z, a and b = 25z), read in variance order
on (L, a, b) and with the top two components on (a, b); the stronger absolute score is reported.
Full-embedding reference: a logistic regression on the 384-dim embedding for sentiment (point-
biserial of its probability), a ridge regression for concreteness (Spearman of its prediction) and
a multinomial logistic regression for topic (AMI of its predicted class). It is context, never a
gate, and for hue it is not a ceiling on the same scale: hue's AMI also depends on how evenly a
topic fills the bins (four topics nested perfectly but spread evenly over 16 bins score about
0.67), while the probe predicts the class directly.

Each claimed row states three facts instead of a verdict. Every claim is a positive association,
so the claimed score keeps its sign, while untrained and label-free scores are taken as absolute
values because the sign of an untrained network or a principal component is arbitrary.

- **Above untrained**: the interval's lower bound exceeds the untrained 97.5th percentile.
- **Beyond label-free**: the paired interval of (score - |label-free score|) lies above 0.
- **Specific** (lightness and chroma): the claimed signal's absolute association is the largest of
  sentiment, Glasgow concreteness and length. The placeholder is shown beside them, not as a rival.

Projectors: each was trained once, at seed 42. The IMDB rows score `artifacts/models/structured_projector.pth`,
trained on IMDB with the sentiment labels and the placeholder list. Each hue <-> topic row scores a
projector trained by the same recipe on that corpus's training split with `sentiment_source: none`
(`artifacts/models/structured_ag_news.pth`, `artifacts/models/structured_newsgroups.pth`). The shipped projector's hue has no
topic label to be scored against, so its hue <-> sentiment row is a diagnostic, not a topic score.

Concreteness norms: Scott, G. G., Keitel, A., Becirspahic, M., Yao, B., & Sereno, S. C. (2019). The Glasgow Norms: Ratings of 5,500 English words on nine scales. Behavior Research Methods, 51(3), 1258-1270. https://doi.org/10.3758/s13428-018-1099-3. The article is CC BY 4.0. Its supplementary CSV is downloaded from the publisher by `./bin/generate`, checked against a pinned SHA-256 and not redistributed here.

Library versions: numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1.

## Claimed axes

| Axis <-> signal | Dataset | Score [95% CI] | Untrained p97.5 | Label-free | Difference [95% CI] | Full embedding | Above untrained | Beyond label-free | Specific |
|---|---|---|---|---|---|---|---|---|---|
| lightness <-> sentiment (point-biserial) | IMDB | 0.6002 [0.581, 0.619] | 0.157 | 0.186 | +0.4138 [0.383, 0.443] | 0.649 | yes | yes | yes |
| chroma <-> concreteness (Spearman) | IMDB | 0.1570 [0.126, 0.187] | 0.116 | 0.053 | +0.1036 [0.062, 0.145] | 0.526 | yes | yes | no |
| hue <-> topic (AMI) | AG News | 0.3084 [0.297, 0.321] | 0.041 | 0.355 | -0.0468 [-0.058, -0.036] | 0.667 | yes | no | n/a |
| hue <-> topic (AMI) | 20 Newsgroups | 0.1843 [0.176, 0.192] | 0.023 | 0.255 | -0.0704 [-0.081, -0.060] | 0.573 | yes | no | n/a |

## Diagnostic

The shipped projector's hue scored against the IMDB sentiment label. IMDB has no topic label.

| Axis <-> signal | Dataset | Score [95% CI] | Untrained p97.5 | Above untrained |
|---|---|---|---|---|
| hue <-> sentiment (AMI) | IMDB | 0.1493 [0.136, 0.163] | 0.012 | yes |

## Specificity

Signed associations of the shipped projector's axes with every document signal on the IMDB test set.

| Axis | Claimed signal | Sentiment | Glasgow concreteness | Placeholder concreteness | Length | Specific |
|---|---|---|---|---|---|---|
| lightness | sentiment | 0.6002 | -0.0099 | -0.0512 | -0.0767 | yes |
| chroma | concreteness | -0.3568 | 0.1570 | 0.2165 | 0.2447 | no |

Spread on the IMDB test documents: lightness SD 7.0 (p5-p95 36.6-58.8); chroma SD 1.2 (p5-p95 70.6-74.5); hue uses 14 of 16 bins.

## Reproduce

```bash
tox -e interpretability -- --config configs/interpretability.yaml --structured-model artifacts/models/structured_projector.pth --topic-datasets ag_news newsgroups --topic-models artifacts/models/structured_ag_news.pth artifacts/models/structured_newsgroups.pth --concreteness-norms artifacts/lexicons/glasgow_norms.csv --max-samples 4000 --null-seeds 50 --bootstrap-resamples 1000 --output-path reports/interpretability.md
```
