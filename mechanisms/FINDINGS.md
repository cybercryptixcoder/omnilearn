# Mechanisms stream: findings (Dec 26, 2026, overnight)

Everything here is a real run on CPU. Setup: frozen base v1 (128 numbers per drawing) unless noted, 300 Quick, Draw!
lesson categories as 60 lessons of 5, train rows 0-1199, test rows 1200-1499, accuracy over every category taught so
far. Settings were chosen on validation rows (train 0-1099, score 1100-1199) and then fixed before any test run.
Memory is reported as **drawings-equivalent**: stored bytes (float32) / 784 bytes (one 28x28 drawing), counting
everything the learner keeps, weights included.

## Headline

**One compact Gaussian per category, in a square-root space, plus the frozen lesson experts, beats the statistics
head by +6.5 points at lesson 60 (54.5% vs 48.0%) and the retrain-everything network by +4 (50.4%), while keeping
no drawings and about 60% of the statistics head's memory.** The gap grows with every lesson (table below).
With the base stream's better base (v1_d30k_mlp) the same learner reaches 59.1% at lesson 60 on validation rows
(statistics head on that base: 52.7%).

The learner is `statfuse.py` (default settings = the proposed one). Browser version of the Gaussian part:
`js/gauss_head.js` (checked against Python on 25 categories: identical predictions, 70.72% both).

## The mechanism, plainly

- The base's 128 numbers are non-negative and skewed (many near zero). Taking their square root makes each
  category's cloud of drawings much closer to a Gaussian (a bell-shaped cloud).
- For each category we keep its average (128 numbers) and the 16 directions in which its drawings vary most, with
  how much they vary (16 x 129 numbers). Every other direction borrows one spread pooled over all categories (one
  128 x 128 matrix for the whole system). Each category's spread is also pulled 20% toward the pooled one.
  That is 2,192 numbers per category (8.8 KB, the bytes of about 11 drawings).
- A new drawing goes to the category whose Gaussian explains it best (highest likelihood). This replaces the trained
  router: nothing has to be retrained when a lesson arrives, and adding a category cannot disturb the others.
- Each lesson's frozen expert (Shrek's original idea, 128 hidden units) still names the category within its lesson.
  Final score = 0.5 x log P(category | Gaussians) + 2 x log P(category | its lesson's expert).
- Teaching a lesson = compute 5 averages and spreads + train one expert (about 1 s). Cost does not grow with lessons
  seen. Exact forgetting of a category = delete its Gaussian (and its expert column).

Known relatives (honest framing): per-category Gaussians with shrinkage and a power transform is the FeCAM / TAP
family (NeurIPS 2023, arXiv 2611.25478); keeping only a few strong directions per category resembles SW-EBP's
"spiked" covariances (arXiv 2612.05668). What is ours: measuring it against the statistics head and retraining on
this setup at equal or smaller memory, the compact 16-direction version, the fusion with frozen per-lesson experts,
and the browser implementation.

## Main result: lesson-by-lesson curves (test rows, mean ± spread over seeds)

<!-- SEEDS -->
lookalike: 2 seeds
| lesson | ridge | gauss | gauss16 | gauss16+experts | fused | big | saved_only | gap gauss16+experts - ridge |
|---|---|---|---|---|---|---|---|---|
| 1 | 89.6 ±0.3 | 88.4 ±0.8 | 89.6 ±0.7 | 90.6 ±1.0 | 90.3 ±0.6 | 89.7 ±0.7 | 82.7 ±2.1 | +1.0 |
| 5 | 74.4 ±1.1 | 72.7 ±0.4 | 73.5 ±1.2 | 74.3 ±0.9 | 75.1 ±0.3 | 75.1 ±0.6 | 59.8 ±1.7 | -0.1 |
| 10 | 70.4 ±3.2 | 70.3 ±2.1 | 70.3 ±2.7 | 71.4 ±2.8 | 72.2 ±2.5 | 71.3 ±2.5 | 55.0 ±3.2 | +1.1 |
| 15 | 67.2 ±1.5 | 68.3 ±1.4 | 68.2 ±1.6 | 69.1 ±1.5 | 69.9 ±1.3 | 68.5 ±1.0 | 52.5 ±1.4 | +1.9 |
| 20 | 64.0 ±1.3 | 66.0 ±1.3 | 66.1 ±1.2 | 66.9 ±1.4 | 67.4 ±1.3 | 65.9 ±1.4 | 49.9 ±0.3 | +2.8 |
| 25 | 60.9 ±2.8 | 63.7 ±2.8 | 63.8 ±2.6 | 64.6 ±2.9 | 65.1 ±2.9 | 62.9 ±2.7 | 47.3 ±2.2 | +3.6 |
| 30 | 58.7 ±2.4 | 61.7 ±2.4 | 62.0 ±2.3 | 62.8 ±2.7 | 63.2 ±2.6 | 60.5 ±2.4 | 45.5 ±1.9 | +4.1 |
| 35 | 55.9 ±2.0 | 59.5 ±2.1 | 59.7 ±1.9 | 60.6 ±2.2 | 60.8 ±2.1 | 58.0 ±1.9 | 42.9 ±1.5 | +4.7 |
| 40 | 54.4 ±1.1 | 58.5 ±1.3 | 58.8 ±1.1 | 59.6 ±1.5 | 59.8 ±1.4 | 56.6 ±1.2 | 41.9 ±1.2 | +5.2 |
| 45 | 52.5 ±1.7 | 57.1 ±2.0 | 57.5 ±1.8 | 58.2 ±2.1 | 58.3 ±2.0 | 55.0 ±1.7 | 40.3 ±2.0 | +5.6 |
| 50 | 50.9 ±0.7 | 55.6 ±1.1 | 56.2 ±1.0 | 56.9 ±1.1 | 56.9 ±1.1 | 53.4 ±0.7 | 38.8 ±1.2 | +5.9 |
| 55 | 49.2 ±0.7 | 54.3 ±0.9 | 54.8 ±0.8 | 55.5 ±0.9 | 55.5 ±0.9 | 51.8 ±0.6 | 37.2 ±0.8 | +6.2 |
| 60 | 48.0 ±0.0 | 53.3 ±0.0 | 53.9 ±0.0 | 54.5 ±0.0 | 54.4 ±0.1 | 50.4 ±0.2 | 36.1 ±0.1 | +6.5 |

random: 2 seeds
| lesson | ridge | gauss | gauss16 | gauss16+experts | fused | big | saved_only | gap gauss16+experts - ridge |
|---|---|---|---|---|---|---|---|---|
| 1 | 94.0 ±0.4 | 93.1 ±0.3 | 93.3 ±0.1 | 94.0 ±0.5 | 94.0 ±0.6 | 93.0 ±1.0 | 87.2 ±1.6 | -0.0 |
| 5 | 79.3 ±2.4 | 78.8 ±2.8 | 78.8 ±2.4 | 79.2 ±2.4 | 80.1 ±2.4 | 80.0 ±2.0 | 66.9 ±2.1 | -0.1 |
| 10 | 72.8 ±0.3 | 73.5 ±0.6 | 73.2 ±0.1 | 73.4 ±0.1 | 74.5 ±0.3 | 74.1 ±0.3 | 58.5 ±0.8 | +0.7 |
| 15 | 68.8 ±0.5 | 70.2 ±1.3 | 70.2 ±0.8 | 70.4 ±0.9 | 71.3 ±1.0 | 70.3 ±1.0 | 54.5 ±0.1 | +1.6 |
| 20 | 64.5 ±1.5 | 66.8 ±1.8 | 66.9 ±1.7 | 67.0 ±1.7 | 67.7 ±1.7 | 66.3 ±1.5 | 50.5 ±1.6 | +2.5 |
| 25 | 61.0 ±1.7 | 63.9 ±2.0 | 64.0 ±2.1 | 64.2 ±2.1 | 64.7 ±1.8 | 62.9 ±1.6 | 47.2 ±1.3 | +3.2 |
| 30 | 58.4 ±1.8 | 61.8 ±2.1 | 62.1 ±2.2 | 62.2 ±2.1 | 62.6 ±2.0 | 60.4 ±1.9 | 45.4 ±1.6 | +3.8 |
| 35 | 56.0 ±1.0 | 59.8 ±1.2 | 60.1 ±1.3 | 60.3 ±1.2 | 60.5 ±1.1 | 58.1 ±0.7 | 43.1 ±1.4 | +4.3 |
| 40 | 53.9 ±0.0 | 57.9 ±0.0 | 58.3 ±0.1 | 58.5 ±0.1 | 58.5 ±0.0 | 55.9 ±0.1 | 41.0 ±0.2 | +4.7 |
| 45 | 52.4 ±0.5 | 56.7 ±0.7 | 57.3 ±0.6 | 57.5 ±0.6 | 57.3 ±0.7 | 54.8 ±0.7 | 39.6 ±0.2 | +5.1 |
| 50 | 50.5 ±0.2 | 55.1 ±0.4 | 55.6 ±0.3 | 55.8 ±0.3 | 55.7 ±0.5 | 52.7 ±0.2 | 38.2 ±0.0 | +5.3 |
| 55 | 49.2 ±0.0 | 54.2 ±0.0 | 54.7 ±0.1 | 54.9 ±0.0 | 54.8 ±0.1 | 51.5 ±0.2 | 36.9 ±0.4 | +5.7 |
| 60 | 48.0 ±0.0 | 53.3 ±0.0 | 53.9 ±0.0 | 54.0 ±0.0 | 53.8 ±0.0 | 50.5 ±0.2 | 35.9 ±0.7 | +6.0 |
<!-- /SEEDS -->

Columns: `ridge` = statistics head (random features D=2048 + running sums, the integrator's reference);
`gauss` = full Gaussian per category (8,384 numbers each); `gauss16` = compact Gaussian alone;
`gauss16+experts` = **proposed**; `fused` = ridge + full Gaussians + experts; `big` = one network retrained on all
drawings so far (breaks the rules); `saved_only` = network trained on 20 saved drawings per category.
Seeds change the lesson order and groups (bench.lessons(seed)); at lesson 60 every order-free method sees the
same 300 categories, so the Gaussians alone give the same number for every seed.

## Memory at lesson 60 (300 categories, 60 lessons)

| Learner | What it keeps | Numbers | Drawings-equivalent | per category |
|---|---|---|---|---|
| 20 saved drawings per category | 6,000 drawings | – | 6,000 | 20 |
| Statistics head D=2048 | Gram 2048x2048 (symmetric) + 2048 per category + random layer | 2.97M | 15,180 | 50.6 |
| Statistics head D=4096 | same at 4096 | 10.1M | 51,750 | 172.5 |
| **Compact Gaussians (gauss16)** | 2,192 per category + one 128x128 | 0.67M | **3,400** | **11.3** |
| **Proposed: compact Gaussians + experts** | above + 60 experts x 17,157 weights | 1.70M | **8,650** | **28.8** |
| Full Gaussians + experts | 8,384 per category + experts | 3.55M | 18,130 | 60.4 |

So the compact Gaussians alone (53.9% at lesson 60) use less memory than 20 saved drawings per category
(saved-only 36.1%) and a fifth of the D=2048 statistics head (48.0%).

## Other designs tried tonight (seed 0, lookalike unless noted)

| Design | Result | Verdict |
|---|---|---|
| Statistics head, D=2048 / 4096 (LDA variant) | 47.9-49.3 / 51.3 at lesson 60 | Matches retrain-everything; known (RanPAC/KLDA) |
| Full-covariance Gaussian per category on raw / x^0.75 / x^0.5 / x^0.35 | 50.7 / 52.7 / 53.7 / 53.2 at lesson 60 | Square root is the sweet spot |
| Growing features (each expert's hidden layer added to the statistics head), old categories replayed from compact generators | 57.0 at lesson 30 vs 60.2 exact head | Loses at fair memory; earlier wins came from generators as big as the raw data. Dropped |
| Old-drawing generators, equal memory, rebuilding the head (lesson 30, exact = 60.2) | 20 saved drawings 44.0; full Gaussian 55.8-57.3; spiked 4 / 8 / 16 directions (644 / 1,160 / 2,192 numbers) 54.8 / 55.1 / 55.4 | Compact Gaussians are 4x smaller than 20 saved drawings and 11 points better as replay, but still lose to exact sums |
| Base that keeps learning (top conv layer, 60 steps per lesson with distillation + 20 saved drawings), statistics head carried into the new feature space by a fitted map | 61.4 vs 60.1 at lesson 30; carried-sum error grows with hops | Small real gain; transport error is the limit |
| End-to-end retrain of the whole base on all data (true ceiling for this base size) | 63.9 at lesson 30, 55.5 at lesson 60 | The proposed learner (54.5 at 60) sits 1 point under it with no data kept |
| Stronger base, short training (residual net, 256 numbers, 30k drawings per base category, 653 steps) | statistics head 52.2 at lesson 60 | Base stream's projector base does the same with v1's size |
| Gaussians + statistics head + experts, D=4096 (feat helper) | 54.1 at lesson 60 | The statistics head adds ~0 once Gaussians are there |
| Four very different skills (proof 3), statistics head D=4096 LDA | 86.7 (big model 86.1, experts + router 80.8) | Head alone already at the ceiling there |

Validation picks (tune_statfuse.py, lookalike seed 0, val rows): r in {0,4,8,16}, alpha in {0.2,0.45,0.7},
weights in {0,0.5,1,2}. Best mean over lessons 10/30/60: full Gaussian + ridge + experts 64.70; compact r=16 +
experts (no ridge) 64.47; Gaussian alone 63.56; ridge + experts 61.04.

## Better base (base stream's `v1_d30k_mlp`, same size as v1)

| lesson | ridge | gauss16 | gauss16 + experts | fused |
|---|---|---|---|---|
<!-- BASE -->
| 10 (val rows) | 76.48 | 75.84 | 77.12 | 77.4 |
| 30 (val rows) | 64.71 | 67.95 | 68.93 | 68.91 |
| 60 (val rows) | 52.68 | 58.31 | 59.08 | 58.98 |
<!-- /BASE -->

## Files

- `statfuse.py` the learner (shared/bench.py and eval/omnibench.py interface). Defaults = proposed settings.
  `SF_NORM_PATH=<feat_norm.pt>` when using another base's features (needs that base's mean/std to undo normalisation).
- `js/gauss_head.js` browser Gaussian head (teach / forget / logProbs), fusion rule in its header.
- `curves.py`, `summarize.py` the lesson-by-lesson runs (results/curves_*.json, logs/curves_*.log).
- `tune_statfuse.py` validation tuning (results/tune_statfuse_lookalike.json).
- `feats_check.py` same settings on another base's features.
- `analytic.py`, `bench.py` statistics head checks; `grow/` generator and growing-feature experiments;
  `feat/` closed-form and QDA sweeps (NOTES.md); `adapt/` base adaptation and ceilings (NOTES.md);
  `base_v2/` stronger-base attempt (NOTES.md).

Rerun: `THREADS=2 python3 curves.py lookalike 0` (about 30 min on 2 threads).
