# Narrative color compass

An ordered outline read as a measured colour trajectory. Each beat's colour is read from its
whole-text (document-level) embedding through the structured mapper -- never the mean of its
sentence colours, which would cancel chroma. What each axis is shown to carry is measured in
`reports/interpretability.md`. Drift is the perceptual distance between consecutive beat
colour histograms; coherence is each beat's distance to the whole-book palette. Beats whose
coherence exceeds the threshold (48.2, metric: wasserstein) are flagged.

Library versions: numpy 2.4.6.

Beats: 7. Flagged: 1.

## Per-beat arc

| beat | title | lightness | chroma | hue_deg | coherence | drift_to_next | flagged |
|---|---|---|---|---|---|---|---|
| 0 | Chapter 1 — The Quiet Harbour | 56.69 | 72.43 | 197.7 | 37.9766 | 6.0868 | no |
| 1 | Chapter 2 — The Wreck on the Rocks | 57.53 | 72.26 | 196.6 | 37.2762 | 62.5052 | no |
| 2 | Chapter 3 — The Letter's Secret | 53.11 | 73.35 | 185.3 | 40.6101 | 29.8514 | no |
| 3 | Chapter 4 — The Long Road | 55.77 | 73.22 | 193.3 | 34.0592 | 61.1780 | no |
| 4 | Chapter 5 — Quarterly Earnings Review | 45.30 | 69.71 | 16.0 | 55.8152 | 49.3279 | yes |
| 5 | Chapter 6 — The Capital in Flames | 53.12 | 72.38 | 201.0 | 21.4934 | 41.9250 | no |
| 6 | Chapter 7 — A New Light | 56.66 | 72.18 | 198.9 | 34.8537 | n/a | no |

## Reproduce

```bash
tox -e compass -- --outline outlines/sample_story.md --config configs/structured.yaml --model-path artifacts/models/structured_projector.pth --codebook-name codebook_4096 --min-beat-chars 200 --drift-threshold 48.2 --mapper-type structured --distance wasserstein --output-path reports/story_compass.md --figure-path reports/figures/story_compass.png
```
