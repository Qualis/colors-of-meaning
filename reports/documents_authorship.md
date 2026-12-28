# Authorship by colour: evaluating and testing against `documents/`

This report evaluates the trained semantic-colour projector on a real authored-document corpus and
measures how much authorship signal survives compressing each paragraph's meaning into a
distribution over a 4,096-colour palette (12 bits per sentence code). It is generated from the local,
git-ignored `./documents/` corpus and is **not** CI-reproducible; regenerate it locally with
the command at the end. The computed tables below are machine-written; only the prose is fixed.

Library versions: numpy 2.4.6, scikit-learn 1.9.1.

## Corpus

`documents/<author>/<work>.txt` — 22 authors, 133 works. The author is the class label; works are stripped of Gutenberg boilerplate, split into paragraphs,
globally de-duplicated, and partitioned by a work-level three-way holdout.

| author | works |
|---|---|
| austen | 6 |
| carroll | 6 |
| conrad | 6 |
| darwin | 6 |
| dickens | 7 |
| dostoevsky | 6 |
| doyle | 7 |
| eliot | 6 |
| hardy | 6 |
| hawthorne | 6 |
| kipling | 6 |
| melville | 6 |
| shelley | 6 |
| smith | 3 |
| stevenson | 6 |
| stoker | 6 |
| thoreau | 6 |
| tolstoy | 6 |
| twain | 7 |
| verne | 6 |
| wells | 7 |
| wilde | 6 |

Per-split paragraph counts at the `paragraphs_per_work` cap of 60:

| split | paragraphs |
|---|---|
| train | 5340 |
| validation | 1258 |
| test | 1320 |

## Held-out test results

Authorship on the held-out test works (chance = 1/22 = 0.0455). The colour rows use a supervised author-contrastive projector.

The colour row shortlists the 100 nearest training paragraphs by cosine similarity over the 4,096 histogram bins (approximate HNSW), then re-ranks them by jensen_shannon distance; ties keep their cosine order. It votes for the most common author among the 5 nearest, a tie going to the author met first.

The document_color control embeds each whole paragraph, maps it through the projector to one colour and stores that colour as three float32. The document_code control embeds each whole paragraph, maps it through the projector to one colour and stores that colour as its 12-bit palette code. Each control row ranks every training paragraph by Euclidean Lab distance, which between one-colour paragraphs is the Earth-Mover distance. Every training paragraph at or within the k-th nearest distance (k = 5) votes and the most common author wins; a tie goes to the smaller summed distance, then the lower label. Because paragraphs that share a code tie, document_code often votes with more than 5.

The hnsw row ranks the full 384-dim whole-paragraph embedding by approximate cosine similarity (HNSW) and votes for the most common author among the 5 nearest, a tie going to the author met first. The tfidf row is logistic regression over a 5,000-term TF-IDF vocabulary, not a vote.

Each whole-text row (document_color, document_code, hnsw) sees at most 256 word-pieces of its paragraph, while the colour histogram sees every sentence.

The projector was trained with author labels on whole-paragraph embeddings. Each control row gives it a whole paragraph, as in training, while the colour histogram feeds it sentences; that may favour the controls, as truncation may favour the histogram. Its checkpoint was selected on one-code-per-paragraph validation accuracy, a noisy selection, and every reference paragraph was in its training set. The split between the full-embedding and colour rows is therefore measured for this checkpoint only, not as a general cost of 12-bit colour.

The test set is 22 works, one per author (1,320 paragraphs), so a difference of a few points between rows is within its noise.

The bits/doc column is the size of the representation each method compares per training paragraph, not the memory of its evaluation index: 12 bits per sentence code for colour, three float32 for document_color, one 12-bit code for document_code, none for tfidf (—), 384 float32 for hnsw. The colour index holds a dense 4,096-bin histogram per paragraph.

| method | bits/doc | test accuracy | macro-F1 |
|---|---|---|---|
| color | 78.1 | 0.1083 | 0.1061 |
| document_color | 96 | 0.1220 | 0.1200 |
| document_code | 12 | 0.1470 | 0.1352 |
| tfidf | — | 0.3720 | 0.3467 |
| hnsw | 12288 | 0.2470 | 0.2373 |
| chance | — | 0.0455 | — |

## The texts as colours

A seeded sample of up to 2,000 paragraphs from the train split at the `paragraphs_per_work` cap set in `configs/documents.yaml`,
each encoded to a colour distribution by the trained projector and projected to 2-D with t-SNE, one
point per paragraph. Points are coloured by author from a ten-colour palette, so when there are more
than ten authors several share a colour. t-SNE keeps local neighbourhoods, not the distances between
groups, so the picture shows the encoding rather than evidence of author clusters:

![Document colour t-SNE](figures/documents_color_tsne.png)

Per-author colour signatures (the dominant palette colours for each author):

![Document colour signatures](figures/documents_color_signatures.png)

### A4 colour image per book

Each work is rendered as an A4 colours-of-meaning sheet — horizontal bands of the book's palette
colours, sized by how often the projector maps the book's sentences to each colour (the `signature`
layout over the book's leading paragraphs). The contact sheet below tiles all of them, ordered by
author, so an author's works sit together (the per-book sheets are the `figures/a4/`
`<author>__<work>.png` files):

![Per-book A4 colour signatures](figures/documents_a4_gallery.png)

These figures regenerate deterministically (byte-identical across runs) with:

```bash
tox -e visualize_documents -- --config configs/documents.yaml --model-path artifacts/models/projector_documents_valsel.pth --codebook-name codebook_documents_valsel --mapper-type supervised --documents-dir ./documents --min-paragraph-chars 200 --paragraphs-per-work 300 --split-strategy work --validation-fraction 0.2 --test-fraction 0.2 --figure-split train --max-figure-samples 2000 --leading-paragraphs 40 --output-dir reports/figures --dpi 150 --columns 12 --top-colors 24
```

### Lossless A4 colour-barcode representation

The signatures above are a *lossy, semantic* rendering. Separately, the lossless codec
(`encode_lossless` / `decode_lossless`) stores each book's **exact** text as printable A4
colour-barcode page(s) that decode back byte-for-byte. Those barcode images are dense data and
are **not** committed — they are git-ignored, regenerable local artifacts.

## Data scaling: does more training data help?

The `paragraphs_per_work` cap controls how much of each book enters training. Training the
val-selected supervised projector at increasing caps and measuring held-out authorship accuracy
on the same fixed test set (multiple seeds each; mean ± population std). The sweep and its manifest
use Jensen-Shannon distance:

| paragraphs_per_work | train paragraphs | test accuracy (mean ± std) | × chance |
|---|---|---|---|
| 60 | 5340 | 0.127 ± 0.016 | 2.79× |
| 150 | 13339 | 0.141 ± 0.012 | 3.10× |
| 300 | 25452 | 0.183 ± 0.018 | 4.03× |

## Reproduce (local; requires `./documents/`)

```bash
tox -e authorship -- --config configs/documents.yaml --model-path artifacts/models/projector_documents_valsel.pth --codebook-name codebook_documents_valsel --mapper-type supervised --documents-dir ./documents --min-paragraph-chars 200 --paragraphs-per-work 60 --split-strategy work --validation-fraction 0.2 --test-fraction 0.2 --distance jensen_shannon --k-neighbors 5 --methods color document_color document_code tfidf hnsw --scaling-seeds 8 --scaling-caps 60 150 300 --scaling-scratch-dir artifacts/scaling_sweep --scaling-manifest reports/data/authorship_scaling.json --output-path reports/documents_authorship.md
```
