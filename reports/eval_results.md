# Scaled, multi-dataset, matched-budget evaluation

Committed evidence for the methods color, document_color, document_code, tfidf, hnsw, plus a chance row per dataset, at a matched sample budget and split. Every row is produced by the command below.

Color rows shortlist the 100 nearest training documents by cosine similarity over the 4,096 histogram bins (approximate HNSW), then re-rank them by exact Earth-Mover distance over the colors each document uses; ties keep their cosine order.

Color rows vote for the most common label among the 5 nearest after re-ranking; a label tie goes to the label met first.

The document_color control embeds the whole text, maps it through the projector to one color and stores that color as three float32. The document_code control embeds the whole text, maps it through the projector to one color and stores that color as its 12-bit palette code. Each control row ranks every training document by Euclidean Lab distance, which between one-color documents is the Earth-Mover distance. Every training document at or within the k-th nearest distance (k = 5) votes and the most common label wins; a label tie goes to the smaller summed distance, then the lower label. Because documents that share a code tie, document_code often votes with more than 5, and it is classification-only.

The hnsw row ranks the full 384-dim whole-text embedding by approximate cosine similarity (HNSW) and votes for the most common label among the 5 nearest; a label tie goes to the label met first.

The tfidf row is logistic regression over a 5,000-term TF-IDF vocabulary, not a vote.

Each whole-text row (document_color, document_code, hnsw) sees at most 256 word-pieces of its document, while the color histogram sees every sentence. The projector was trained with labels on whole-text embeddings. Each control row gives it a whole text, as in training, while the color histogram feeds it sentences. That may favor the controls, as truncation may favor the histogram.

The chance row is the exact expectation of uniformly random labels and of a uniformly random ranking of the training documents, scored as every row is. Recall@k means a same-class document in the top k; MRR is truncated at depth 10. Macro-F1 is not computed for chance.

The bits/doc column is the size of the representation each method compares per training document, not the memory of its evaluation index: 12 bits per sentence code for color, three float32 for document_color, one 12-bit code for document_code, none for tfidf (n/a), 384 float32 for hnsw. The color index holds a dense 4,096-bin histogram per document.

Library versions: numpy 2.4.6, scipy 1.17.1, POT 0.9.7.post1.

## Results

Classification metrics for every method; label-based MRR and recall@k for the retrieval-capable methods (color, document_color, hnsw). Retrieval cells are skipped and shown as n/a for the classification-only methods (document_code, tfidf). document_code is classification-only because documents that share a palette code tie, so any single ranking of them is arbitrary; scoring the expectation over tie orders is a follow-up. Always guessing the most frequent training label scores ag_news 0.2500, imdb 0.5000, newsgroups 0.0535.

| dataset | method | distance | budget | accuracy | macro_f1 | bits/doc | mrr | recall@k | seconds |
|---|---|---|---|---|---|---|---|---|---|
| ag_news | color | wasserstein | 4000 | 0.8157 | 0.8158 | 25.1 | 0.8466 | 1:0.7817 5:0.9343 10:0.9688 | 223.0 |
| ag_news | document_color | euclidean | 4000 | 0.8175 | 0.8177 | 96 | 0.8446 | 1:0.7808 5:0.9287 10:0.9550 | 32.1 |
| ag_news | document_code | euclidean | 4000 | 0.8157 | 0.8159 | 12 | n/a | n/a | 32.5 |
| ag_news | tfidf | n/a | 4000 | 0.8630 | 0.8624 | n/a | n/a | n/a | 7.8 |
| ag_news | hnsw | cosine | 4000 | 0.8890 | 0.8890 | 12288 | 0.9046 | 1:0.8575 5:0.9657 10:0.9830 | 38.3 |
| ag_news | chance | n/a | 4000 | 0.2500 | n/a | n/a | 0.4580 | 1:0.2500 5:0.7629 10:0.9439 | n/a |
| imdb | color | wasserstein | 4000 | 0.5395 | 0.5391 | 180.0 | 0.7072 | 1:0.5270 5:0.9600 10:0.9960 | 643.8 |
| imdb | document_color | euclidean | 4000 | 0.5457 | 0.5457 | 96 | 0.7117 | 1:0.5308 5:0.9653 10:0.9970 | 104.4 |
| imdb | document_code | euclidean | 4000 | 0.5673 | 0.5668 | 12 | n/a | n/a | 104.1 |
| imdb | tfidf | n/a | 4000 | 0.8468 | 0.8467 | n/a | n/a | n/a | 5.4 |
| imdb | hnsw | cosine | 4000 | 0.6895 | 0.6863 | 12288 | 0.7765 | 1:0.6402 5:0.9643 10:0.9955 | 105.9 |
| imdb | chance | n/a | 4000 | 0.5000 | n/a | n/a | 0.6931 | 1:0.5000 5:0.9688 10:0.9990 | n/a |
| newsgroups | color | wasserstein | 4000 | 0.1953 | 0.1901 | 235.6 | 0.3095 | 1:0.1835 5:0.4718 10:0.6525 | 487.4 |
| newsgroups | document_color | euclidean | 4000 | 0.1787 | 0.1704 | 96 | 0.2853 | 1:0.1585 5:0.4527 10:0.6282 | 79.9 |
| newsgroups | document_code | euclidean | 4000 | 0.1948 | 0.1868 | 12 | n/a | n/a | 81.0 |
| newsgroups | tfidf | n/a | 4000 | 0.6100 | 0.5882 | n/a | n/a | n/a | 5.5 |
| newsgroups | hnsw | cosine | 4000 | 0.6657 | 0.6484 | 12288 | 0.7197 | 1:0.6272 5:0.8442 10:0.9038 | 81.9 |
| newsgroups | chance | n/a | 4000 | 0.0500 | n/a | n/a | 0.1317 | 1:0.0505 5:0.2282 10:0.4042 | n/a |

## Reproduce

```bash
tox -e eval_suite -- --config configs/agnews_full.yaml --datasets ag_news imdb newsgroups --methods color document_color document_code tfidf hnsw --distance wasserstein --task both --budget 4000 --budgets 4000 4000 4000 --k-values 1 5 10 --model-path artifacts/models/projector.pth --codebook-name codebook_4096 --mapper-type supervised --k-neighbors 5 --output-path reports/eval_results.md
```
