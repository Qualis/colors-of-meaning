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

Classification metrics for every method; label-based MRR and recall@k for the retrieval-capable methods (color, document_color, hnsw). Retrieval cells are skipped and shown as n/a for the classification-only methods (document_code, tfidf). document_code is classification-only because documents that share a palette code tie, so any single ranking of them is arbitrary; scoring the expectation over tie orders is a follow-up. Always guessing the most frequent training label scores ag_news 0.2500, imdb 0.5000, newsgroups 0.0533.

| dataset | method | distance | budget | accuracy | macro_f1 | bits/doc | mrr | recall@k | seconds |
|---|---|---|---|---|---|---|---|---|---|
| ag_news | color | wasserstein | 4000 | 0.8157 | 0.8158 | 25.1 | 0.8466 | 1:0.7817 5:0.9343 10:0.9688 | 241.6 |
| ag_news | document_color | euclidean | 4000 | 0.8175 | 0.8177 | 96 | 0.8446 | 1:0.7808 5:0.9287 10:0.9550 | 35.1 |
| ag_news | document_code | euclidean | 4000 | 0.8157 | 0.8159 | 12 | n/a | n/a | 33.7 |
| ag_news | tfidf | n/a | 4000 | 0.8630 | 0.8624 | n/a | n/a | n/a | 7.9 |
| ag_news | hnsw | cosine | 4000 | 0.8890 | 0.8890 | 12288 | 0.9046 | 1:0.8575 5:0.9657 10:0.9830 | 36.7 |
| ag_news | chance | n/a | 4000 | 0.2500 | n/a | n/a | 0.4580 | 1:0.2500 5:0.7629 10:0.9439 | n/a |
| imdb | color | wasserstein | 600 | 0.5333 | 0.5332 | 180.5 | 0.7295 | 1:0.5550 5:0.9767 10:0.9967 | 69.8 |
| imdb | document_color | euclidean | 600 | 0.5267 | 0.5260 | 96 | 0.7326 | 1:0.5617 5:0.9683 10:1.0000 | 19.9 |
| imdb | document_code | euclidean | 600 | 0.5383 | 0.5373 | 12 | n/a | n/a | 22.4 |
| imdb | tfidf | n/a | 600 | 0.7767 | 0.7765 | n/a | n/a | n/a | 4.5 |
| imdb | hnsw | cosine | 600 | 0.6417 | 0.6265 | 12288 | 0.7566 | 1:0.6100 5:0.9500 10:0.9967 | 19.7 |
| imdb | chance | n/a | 600 | 0.5000 | n/a | n/a | 0.6933 | 1:0.5000 5:0.9693 10:0.9991 | n/a |
| newsgroups | color | wasserstein | 600 | 0.1783 | 0.1695 | 246.2 | 0.2690 | 1:0.1417 5:0.4483 10:0.6117 | 74.1 |
| newsgroups | document_color | euclidean | 600 | 0.1633 | 0.1531 | 96 | 0.2560 | 1:0.1250 5:0.4333 10:0.6200 | 15.2 |
| newsgroups | document_code | euclidean | 600 | 0.1450 | 0.1310 | 12 | n/a | n/a | 19.1 |
| newsgroups | tfidf | n/a | 600 | 0.4517 | 0.4058 | n/a | n/a | n/a | 2.7 |
| newsgroups | hnsw | cosine | 600 | 0.5867 | 0.5637 | 12288 | 0.6363 | 1:0.5150 5:0.8050 10:0.8900 | 24.0 |
| newsgroups | chance | n/a | 600 | 0.0500 | n/a | n/a | 0.1320 | 1:0.0505 5:0.2287 10:0.4061 | n/a |

## Reproduce

```bash
tox -e eval_suite -- --datasets ag_news imdb newsgroups --methods color document_color document_code tfidf hnsw --distance wasserstein --budgets 4000 600 600 --config configs/agnews_full.yaml --mapper-type unconstrained --model-path artifacts/models/projector.pth --codebook-path codebook_4096 --k-neighbors 5 --task both --k-values 1 5 10
```
