# Rate-distortion frontier for semantic color compression

The ~1024:1 headline is one operating point; this report measures the whole frontier.
Each codec is swept across bit budgets and its native distortion recorded: color-VQ over
grid resolutions (bits = log2(bins)), Product Quantization over subquantizers matched to the
same bits, and gzip as a single data-dependent point. The color codec additionally records a
k-NN classification accuracy at each budget, so the cost of compression is shown in both
perceptual distortion (ΔE for color-VQ, MSE for gzip/PQ) and task accuracy at matched budgets.

Library versions: numpy 2.4.6, scikit-learn 1.9.1.

## Rate-distortion points

| method | bits/token | distortion | metric | accuracy |
|---|---|---|---|---|
| color_vq | 3.00 | 116.701599 | ΔE | 0.6570 |
| color_vq | 6.00 | 36.219646 | ΔE | 0.7380 |
| color_vq | 9.00 | 14.470974 | ΔE | 0.7970 |
| color_vq | 12.00 | 6.793317 | ΔE | 0.7480 |
| gzip | 11392.83 | 0.000000 | MSE | n/a |
| pq | 3.00 | 0.002241 | MSE | n/a |
| pq | 6.00 | 0.002237 | MSE | n/a |
| pq | 9.00 | 0.002225 | MSE | n/a |
| pq | 12.00 | 0.002228 | MSE | n/a |

## Matched-budget comparison

| bits/token | method | distortion | metric |
|---|---|---|---|
| 3.00 | color_vq | 116.701599 | ΔE |
| 3.00 | pq | 0.002241 | MSE |
| 6.00 | color_vq | 36.219646 | ΔE |
| 6.00 | pq | 0.002237 | MSE |
| 9.00 | color_vq | 14.470974 | ΔE |
| 9.00 | pq | 0.002225 | MSE |
| 12.00 | color_vq | 6.793317 | ΔE |
| 12.00 | pq | 0.002228 | MSE |

## Pareto frontier

The envelope is the geometric lower-left set over (bits, native distortion). Distortion
metrics differ across codecs (ΔE for color-VQ, MSE for gzip/PQ), so cross-codec domination
is not directly comparable; read each codec's own curve in the figure rather than comparing
ΔE against MSE as if they were one number.

| method | bits/token | distortion | metric |
|---|---|---|---|
| color_vq | 3.00 | 116.701599 | ΔE |
| pq | 3.00 | 0.002241 | MSE |
| color_vq | 6.00 | 36.219646 | ΔE |
| pq | 6.00 | 0.002237 | MSE |
| color_vq | 9.00 | 14.470974 | ΔE |
| pq | 9.00 | 0.002225 | MSE |
| color_vq | 12.00 | 6.793317 | ΔE |
| gzip | 11392.83 | 0.000000 | MSE |

## Rate-accuracy diagnosis

The accuracy column above is one distance at one seed. This section re-runs the rate-accuracy axis under
every requested distance and seed at a fixed projector, so a peak that moves with the distance can be told
apart from a peak that belongs to the bit budget. Seeds vary the evaluation sample draw.

| distance | bits/token | mean accuracy | sd | seeds |
|---|---|---|---|---|
| jensen_shannon | 3.00 | 0.6240 | 0.0580 | 3 |
| jensen_shannon | 6.00 | 0.7177 | 0.0263 | 3 |
| jensen_shannon | 9.00 | 0.7777 | 0.0253 | 3 |
| jensen_shannon | 12.00 | 0.7313 | 0.0160 | 3 |
| wasserstein | 3.00 | 0.6240 | 0.0580 | 3 |
| wasserstein | 6.00 | 0.7243 | 0.0266 | 3 |
| wasserstein | 9.00 | 0.7967 | 0.0153 | 3 |
| wasserstein | 12.00 | 0.7970 | 0.0072 | 3 |

Under `jensen_shannon` accuracy peaks at 9.00 bits (0.7777) and reads 0.7313 at 12.00 bits.
Under `wasserstein` accuracy peaks at 12.00 bits (0.7970) and reads 0.7970 at 12.00 bits.

The inversion appears only under `jensen_shannon`, so it is a metric artifact rather than a property of the bit budget.

## Reproduce

```bash
tox -e rate_distortion -- --config configs/base.yaml --dataset ag_news --source dataset --documents-dir ./documents --min-paragraph-chars 200 --paragraphs-per-work 60 --split-strategy work --validation-fraction 0.2 --test-fraction 0.2 --budgets 2 4 8 16 --methods color_vq gzip pq --model-path artifacts/models/projector.pth --mapper-type supervised --distance jensen_shannon wasserstein --seeds 42 43 44 --k-neighbors 5 --with-accuracy --max-samples 1000 --output-path reports/rate_distortion.md --figure-path reports/figures/rate_distortion.png
```
