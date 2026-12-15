# Scaled, multi-dataset, matched-budget evaluation

Committed evidence for the color method against the TF-IDF and HNSW baselines at a matched sample
budget and split. Every row is produced by the command below.
Color rows are re-ranked by exact Earth-Mover distance over the colors each document uses.

Library versions: numpy 2.4.6, scipy 1.17.1, POT 0.9.7.post1.

## Results

Classification metrics for every method; label-based MRR and recall@k for the retrieval-capable methods (color, hnsw). TF-IDF is classification-only, so its retrieval cells are skipped and shown as n/a.

| dataset | method | distance | budget | accuracy | macro_f1 | bits/token | mrr | recall@k | seconds |
|---|---|---|---|---|---|---|---|---|---|
| ag_news | color | wasserstein | 4000 | 0.8157 | 0.8158 | 12.00 | 0.8466 | 1:0.7817 5:0.9343 10:0.9688 | 725.0 |
| ag_news | tfidf | n/a | 4000 | 0.8630 | 0.8624 | n/a | n/a | n/a | 9.2 |
| ag_news | hnsw | n/a | 4000 | 0.8890 | 0.8890 | 12288.00 | 0.9046 | 1:0.8575 5:0.9657 10:0.9830 | 63.1 |
| imdb | color | wasserstein | 600 | 0.5333 | 0.5332 | 12.00 | 0.7295 | 1:0.5550 5:0.9767 10:0.9967 | 162.3 |
| imdb | tfidf | n/a | 600 | 0.7767 | 0.7765 | n/a | n/a | n/a | 4.5 |
| imdb | hnsw | n/a | 600 | 0.6417 | 0.6265 | 12288.00 | 0.7566 | 1:0.6100 5:0.9500 10:0.9967 | 25.9 |
| newsgroups | color | wasserstein | 600 | 0.1783 | 0.1695 | 12.00 | 0.2690 | 1:0.1417 5:0.4483 10:0.6117 | 156.1 |
| newsgroups | tfidf | n/a | 600 | 0.4517 | 0.4058 | n/a | n/a | n/a | 2.8 |
| newsgroups | hnsw | n/a | 600 | 0.5867 | 0.5637 | 12288.00 | 0.6363 | 1:0.5150 5:0.8050 10:0.8900 | 19.1 |

## Reproduce

```bash
tox -e eval_suite -- --datasets ag_news imdb newsgroups --methods color tfidf hnsw --distance wasserstein --budgets 4000 600 600 --config configs/agnews_full.yaml --mapper-type unconstrained --task both --k-values 1 5 10
```
