# Mechanisms stream: findings (Dec 26, 2026, overnight)

Everything here is a real run on CPU. Setup: frozen base v1 (128 numbers per drawing) unless noted, 300 Quick, Draw!
lesson categories as 60 lessons of 5, train rows 0-1199, test rows 1200-1499, accuracy over every category taught so
far. Settings were chosen on validation rows (train 0-1099, score 1100-1199) and then fixed before any test run.
Memory is reported as **drawings-equivalent**: stored bytes (float32) / 784 bytes (one 28x28 drawing), counting
everything the learner keeps, weights included.

## Headline

**Summary (14:00 UTC): on frozen features the best fair learner sits 1.4 points under retrain-everything without copies (60.1 vs 61.6 on v1_mlp_2m) and about 2 points under it with copies (61.5 vs 63.5). It leads every same-memory method by 11-13 points.**

**One compact Gaussian per category, in a square-root space, plus the frozen lesson experts, beats the statistics
head by +6.4 points at lesson 60 (54.4% vs 48.0%, 3 seeds) while keeping no drawings and about 60% of the statistics
head's memory (29 drawings' worth per category).** The gap grows with every lesson (table below). It sits 1.4 points
under the eval stream's properly tuned retrain-everything network (55.8%), and 1 point under an end-to-end retrain of
the whole base on all data (55.5%). (Earlier I quoted "+4 over retrain-everything"; that used the repo's under-trained
50.4% network, so it does not hold.) Verified independently by the eval stream (eval/VERIFIED.md section 6): 54.4% /
54.0%, no leaks, flat cost; at equal memory, a network on 44 saved rows per category gets 42.5%, so +11 points.
With the base stream's better base (v1_d30k_mlp, same size) the same learner reaches **58.7%** at lesson 60 on test
rows (statistics head on that base: 52.3%).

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

## Newest base + varied copies: 0.3 points under the tuned retrain-everything network (Dec 26, ~12:30 UTC)

Base: the base stream's `v1_mlp_2m` (same size as v1). Two changes, no extra memory (still 29 drawings' worth per
category, no drawings kept):
1. **Varied copies.** While a lesson's drawings are present, each is also shown to the frozen base as 4 slightly
   rotated / scaled / shifted copies (rotation up to ±0.15 rad, scale ±10%, shift ±8% of the frame). The Gaussians and
   the expert are fitted on all of them; then everything is thrown away as before. When answering, the test drawing
   is also looked at in 4 varied copies and the answers are averaged. Costs 5 base passes per answer.
2. **Lesson-level term.** Score = 0.5 x log P(category | Gaussians) + 2 x log P(category | its lesson's expert)
   + 0.5 x log P(lesson | Gaussians), where P(lesson) sums the Gaussians' probability over the lesson's 5 categories.
Chosen on validation rows (seed 0, lookalike; augx.py): variation strength 1.0 vs 1.6 equal (61.4 / 61.3 at lesson 60),
mixing grid g in {0.25,0.5,1}, e in {0.5,1,2,4}, l in {0,0.5,1}. Then test rows once, 3 seeds (curves_aug.py):

lookalike: 3 seeds (base v1_mlp_2m, test rows)
| lesson | statistics head | Gaussians + experts | copies: Gaussians | **copies: Gaussians + experts** |
|---|---|---|---|---|
| 1 | 91.5 ±0.6 | 91.7 ±0.2 | 91.3 ±0.6 | 91.8 ±0.5 |
| 10 | 75.7 ±2.5 | 76.6 ±2.3 | 76.6 ±2.1 | 77.4 ±2.0 |
| 20 | 69.0 ±1.4 | 71.6 ±1.0 | 71.8 ±1.1 | 72.5 ±1.2 |
| 30 | 64.6 ±2.0 | 68.3 ±1.9 | 68.7 ±1.9 | 69.3 ±1.9 |
| 40 | 59.7 ±1.2 | 64.5 ±1.3 | 64.9 ±1.2 | 65.5 ±1.2 |
| 50 | 56.8 ±0.5 | 62.4 ±0.6 | 62.9 ±0.6 | 63.5 ±0.6 |
| 60 | 53.9 ±0.1 | 60.1 ±0.1 | 60.7 ±0.0 | 61.3 ±0.1 |

random: 3 seeds (base v1_mlp_2m, test rows)
| lesson | statistics head | Gaussians + experts | copies: Gaussians | **copies: Gaussians + experts** |
|---|---|---|---|---|
| 1 | 94.6 ±1.3 | 94.6 ±0.9 | 94.3 ±1.1 | 94.7 ±1.0 |
| 10 | 78.4 ±2.5 | 79.1 ±2.5 | 79.6 ±2.3 | 79.9 ±2.3 |
| 20 | 70.5 ±2.0 | 72.9 ±1.8 | 73.6 ±1.7 | 73.8 ±1.8 |
| 30 | 64.7 ±1.8 | 68.2 ±1.8 | 69.1 ±1.9 | 69.2 ±1.8 |
| 40 | 59.7 ±0.5 | 64.2 ±0.5 | 65.1 ±0.6 | 65.3 ±0.5 |
| 50 | 56.6 ±0.6 | 61.8 ±0.7 | 62.8 ±0.8 | 62.9 ±0.7 |
| 60 | 53.9 ±0.1 | 59.7 ±0.0 | 60.7 ±0.0 | 60.8 ±0.1 |

Tuned retrain-everything network on this base (eval stream): **61.6%** at lesson 60. Lookalike 61.3 ± 0.1 is 0.3 under
it; random 60.8 is 0.8 under. Caveat: the retrain-everything network was not given varied copies; with them it would
likely rise too. Statistics head on this base: 53.9%.


**8 copies instead of 4** (validation 61.9 vs 61.7; then test rows, 3 seeds):

lookalike: 3 seeds (base v1_mlp_2m, test rows)
| lesson | statistics head | Gaussians + experts | copies: Gaussians | **copies: Gaussians + experts** |
|---|---|---|---|---|
| 1 | 91.5 ±0.6 | 91.7 ±0.2 | 91.3 ±0.5 | 91.8 ±0.4 |
| 10 | 75.7 ±2.5 | 76.6 ±2.5 | 76.7 ±2.0 | 77.5 ±2.2 |
| 20 | 69.0 ±1.4 | 71.6 ±1.1 | 72.0 ±1.0 | 72.7 ±1.0 |
| 30 | 64.6 ±2.0 | 68.3 ±1.9 | 68.9 ±1.8 | 69.5 ±1.8 |
| 40 | 59.7 ±1.2 | 64.5 ±1.3 | 65.2 ±1.1 | 65.8 ±1.1 |
| 50 | 56.8 ±0.5 | 62.4 ±0.6 | 63.2 ±0.6 | 63.7 ±0.6 |
| 60 | 53.9 ±0.1 | 60.1 ±0.0 | 61.0 ±0.0 | 61.5 ±0.0 |

random: 3 seeds (base v1_mlp_2m, test rows)
| lesson | statistics head | Gaussians + experts | copies: Gaussians | **copies: Gaussians + experts** |
|---|---|---|---|---|
| 1 | 94.6 ±1.3 | 94.5 ±0.9 | 94.5 ±0.9 | 94.8 ±1.0 |
| 10 | 78.4 ±2.5 | 79.1 ±2.5 | 79.8 ±2.3 | 80.0 ±2.4 |
| 20 | 70.5 ±2.0 | 72.9 ±1.9 | 73.8 ±1.9 | 74.0 ±1.9 |
| 30 | 64.7 ±1.8 | 68.2 ±1.8 | 69.3 ±1.9 | 69.5 ±1.9 |
| 40 | 59.7 ±0.5 | 64.2 ±0.5 | 65.4 ±0.5 | 65.5 ±0.5 |
| 50 | 56.6 ±0.6 | 61.8 ±0.7 | 63.0 ±0.7 | 63.2 ±0.8 |
| 60 | 53.9 ±0.1 | 59.7 ±0.0 | 61.0 ±0.0 | 61.1 ±0.0 |

**Eval stream's check (12:27 UTC):** the 4-copy result reproduces (61.3 / 60.8), but the retrain-everything network
given the same 5 views rises to **63.5%**, so with copies the gap to the ceiling is 2.2 points (8 copies: about 2.0),
not smaller. Same-memory replay with the copies gets 48.4%, so the lead at equal memory is about 13 points.
Cost per answer: 5 base passes (4 copies) or 9 (8 copies) instead of 1, so **not recommended for the app**.
For the app keep the plain version: 60.1 / 59.7% at lesson 60, 1 base pass + 300 Gaussian scores per answer
(about 5 MFLOP, a few ms in JS), 29 drawings' worth of memory per category, no drawings kept.

## Main result: lesson-by-lesson curves (test rows, mean ± spread over seeds)

<!-- SEEDS -->
lookalike: 3 seeds
| lesson | ridge | gauss | gauss16 | gauss16+experts | fused | big | saved_only | gap gauss16+experts - ridge |
|---|---|---|---|---|---|---|---|---|
| 1 | 89.4 ±0.4 | 88.7 ±0.7 | 89.7 ±0.6 | 90.4 ±0.8 | 90.4 ±0.4 | 89.6 ±0.5 | 82.8 ±1.5 | +1.0 |
| 5 | 76.6 ±3.8 | 75.1 ±4.2 | 75.7 ±4.0 | 76.5 ±3.8 | 77.2 ±3.7 | 77.2 ±3.7 | 62.3 ±4.4 | -0.1 |
| 10 | 71.1 ±2.6 | 71.1 ±2.1 | 71.2 ±2.5 | 72.2 ±2.4 | 73.0 ±2.2 | 72.3 ±2.5 | 56.0 ±2.8 | +1.1 |
| 15 | 67.2 ±1.1 | 68.1 ±1.0 | 68.1 ±1.1 | 69.1 ±1.0 | 69.7 ±1.0 | 68.5 ±0.7 | 52.8 ±1.1 | +1.9 |
| 20 | 64.1 ±0.9 | 65.9 ±1.0 | 66.0 ±0.9 | 66.8 ±1.0 | 67.3 ±1.0 | 65.7 ±1.0 | 49.8 ±0.3 | +2.7 |
| 25 | 61.4 ±2.1 | 63.9 ±2.0 | 64.1 ±1.9 | 64.8 ±2.1 | 65.3 ±2.1 | 63.2 ±2.0 | 47.9 ±1.9 | +3.5 |
| 30 | 59.2 ±1.9 | 62.2 ±1.9 | 62.5 ±1.9 | 63.2 ±2.1 | 63.6 ±2.0 | 61.1 ±2.0 | 46.0 ±1.6 | +4.1 |
| 35 | 56.2 ±1.5 | 59.9 ±1.6 | 60.1 ±1.5 | 60.9 ±1.7 | 61.2 ±1.6 | 58.4 ±1.4 | 43.3 ±1.3 | +4.7 |
| 40 | 54.0 ±0.9 | 58.1 ±1.2 | 58.4 ±1.0 | 59.1 ±1.3 | 59.3 ±1.2 | 56.2 ±1.1 | 41.6 ±0.9 | +5.1 |
| 45 | 52.3 ±1.3 | 56.8 ±1.5 | 57.3 ±1.4 | 57.9 ±1.6 | 58.0 ±1.5 | 54.7 ±1.3 | 40.1 ±1.4 | +5.5 |
| 50 | 51.0 ±0.5 | 55.7 ±0.8 | 56.2 ±0.7 | 56.9 ±0.8 | 56.9 ±0.8 | 53.3 ±0.5 | 38.8 ±0.8 | +5.9 |
| 55 | 49.4 ±0.6 | 54.5 ±0.8 | 55.0 ±0.7 | 55.6 ±0.7 | 55.7 ±0.7 | 51.9 ±0.5 | 37.5 ±0.7 | +6.2 |
| 60 | 48.0 ±0.0 | 53.3 ±0.0 | 53.9 ±0.0 | 54.4 ±0.1 | 54.3 ±0.1 | 50.5 ±0.2 | 36.0 ±0.2 | +6.4 |

random: 3 seeds
| lesson | ridge | gauss | gauss16 | gauss16+experts | fused | big | saved_only | gap gauss16+experts - ridge |
|---|---|---|---|---|---|---|---|---|
| 1 | 93.4 ±1.0 | 92.6 ±0.9 | 92.8 ±0.8 | 93.3 ±1.2 | 93.4 ±1.2 | 92.5 ±1.1 | 87.0 ±1.2 | -0.1 |
| 5 | 80.2 ±2.2 | 79.7 ±2.5 | 79.8 ±2.3 | 80.1 ±2.4 | 81.0 ±2.2 | 80.8 ±2.1 | 67.8 ±2.2 | -0.0 |
| 10 | 74.3 ±2.6 | 74.9 ±2.4 | 74.8 ±2.7 | 75.0 ±2.6 | 75.9 ±2.5 | 75.6 ±2.5 | 60.2 ±3.0 | +0.7 |
| 15 | 69.6 ±1.4 | 70.9 ±1.4 | 71.0 ±1.5 | 71.1 ±1.4 | 72.1 ±1.5 | 71.0 ±1.5 | 54.9 ±0.7 | +1.5 |
| 20 | 65.5 ±2.0 | 67.6 ±1.9 | 67.8 ±1.9 | 67.9 ±2.0 | 68.7 ±2.0 | 67.2 ±1.9 | 51.1 ±1.6 | +2.4 |
| 25 | 62.1 ±2.3 | 64.8 ±2.0 | 65.0 ±2.3 | 65.2 ±2.3 | 65.8 ±2.2 | 64.0 ±2.2 | 48.1 ±1.8 | +3.1 |
| 30 | 59.1 ±1.7 | 62.3 ±1.7 | 62.7 ±1.9 | 62.9 ±1.9 | 63.2 ±1.7 | 61.1 ±1.8 | 45.8 ±1.3 | +3.8 |
| 35 | 56.4 ±1.0 | 60.1 ±0.9 | 60.5 ±1.1 | 60.7 ±1.1 | 60.9 ±1.0 | 58.6 ±1.0 | 43.3 ±1.0 | +4.3 |
| 40 | 54.1 ±0.4 | 58.0 ±0.3 | 58.6 ±0.4 | 58.8 ±0.4 | 58.8 ±0.5 | 56.2 ±0.5 | 41.2 ±0.4 | +4.7 |
| 45 | 52.6 ±0.5 | 56.9 ±0.6 | 57.5 ±0.6 | 57.7 ±0.6 | 57.6 ±0.7 | 55.0 ±0.7 | 39.8 ±0.3 | +5.0 |
| 50 | 50.8 ±0.5 | 55.5 ±0.8 | 56.1 ±0.8 | 56.3 ±0.8 | 56.1 ±0.8 | 53.1 ±0.7 | 38.4 ±0.4 | +5.4 |
| 55 | 49.4 ±0.4 | 54.4 ±0.5 | 55.0 ±0.5 | 55.2 ±0.5 | 55.1 ±0.5 | 51.9 ±0.6 | 37.0 ±0.3 | +5.8 |
| 60 | 48.0 ±0.0 | 53.3 ±0.0 | 53.9 ±0.0 | 54.0 ±0.0 | 53.8 ±0.0 | 50.4 ±0.1 | 35.9 ±0.5 | +6.0 |
<!-- /SEEDS -->

Columns: `ridge` = statistics head (random features D=2048 + running sums, the integrator's reference);
`gauss` = full Gaussian per category (8,384 numbers each); `gauss16` = compact Gaussian alone;
`gauss16+experts` = **proposed**; `fused` = ridge + full Gaussians + experts; `big` = the repo's network retrained on all
drawings so far (breaks the rules; under-trained, the eval stream's tuned version gets 55.8 at lesson 60); `saved_only` = network trained on 20 saved drawings per category.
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
| End-to-end retrain of the whole base on all data (2 epochs, still rising) | 63.9 at lesson 30, 55.5 at lesson 60 | The proposed learner (54.4 at 60) sits 1 point under it with no data kept |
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
| 10 (test rows) | 75.61 | 76.05 | 77.11 | 77.42 |
| 30 (test rows) | 64.65 | 67.86 | 68.6 | 68.76 |
| 60 (test rows) | 52.28 | 58.08 | 58.73 | 58.65 |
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
