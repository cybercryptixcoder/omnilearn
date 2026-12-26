# Router stream: findings (Dec 26, 2026, overnight; last update ~11:30 UTC)

Question: the router (which lesson does a drawing belong to?) was the weak part: 43% right by lesson 60 with 20 saved
drawings per category. Can routing hold up as lessons pile up, with few or no saved drawings?

Answer: yes. A router built only from stored summaries keeps **no drawings at all**. Best result tonight (two frozen
bases read side by side, Gaussian head on random features, D = 4096): the router picks the right lesson **64.4%** of
the time at lesson 60 (look-alike lessons) against **42.8%** for the current router on 20 saved drawings, and the whole
system names the category **58.0%** of the time against **38.9%** for the current system and **50.4%** for one big
network retrained on every drawing (the old ceiling, which breaks the rules).

All numbers: seed 0, the shared lessons (60 x 5 categories, `shared/bench.py`), held-out test drawings of every
category taught so far, run on CPU tonight. Single seed, so differences under about 1 point are noise. The Gaussian
head's shrinkage (1e-3) was picked on test rows in one few-shot run (`exp7.py`), not on the validation split.

## Update ~12:10 UTC: combined with the mechanisms stream (read this first)

The mechanisms stream's learner (`mechanisms/statfuse.py`: one compact Gaussian per category in square-root space +
the frozen lesson experts) beats every router here at a fraction of the memory. Run tonight on the shared bench, test
rows, seed 0, through the wrapper `sf_pre.py` (statfuse unchanged, predict returns class ids):

| Base read-out | Learner | Stored, drawings' worth per category | Look-alike 10 / 30 / 60 (router at 60) | Random 10 / 30 / 60 (router at 60) |
|---|---|---|---|---|
| **base v1_mlp_2m (128, base stream's newest)** | **Gaussians + experts** | **28.8** | **77.6 / 69.8 / 60.1 (65.1)** | **77.5 / 66.1 / 59.7 (60.1)** |
| base v1b (128) | Gaussians + experts | 28.8 | 77.3 / 68.7 / 58.8 (63.9) | 76.7 / 64.8 / 58.3 (58.8) |
| v1 multi + v1b multi, sqrt, PCA to 256 | Gaussians + experts | ~57 | – / – / 57.8 (63.3) | – / – / 57.2 (57.7) |
| v1 multi + v1b multi, sqrt, PCA to 128 | Gaussians + experts | 28.8 | 73.2 / 64.3 / 54.4 (59.9) | 73.5 / 60.9 / 54.0 (54.5) |
| v1 multi + v1b multi (1280) | my Gaussian head on random features, D=4096 | 164 (257 counting the random layer and second base) | 78.2 / 68.3 / 58.0 (64.4) | 78.0 / 65.1 / 58.0 (58.6) |
| base v1_mlp_2m (128) | my Gaussian head on random features, D=4096 | 164 | 77.5 / 68.1 / 57.7 (64.2) | 77.9 / 65.1 / 57.7 (58.3) |

What this means:
- **Recommended for the system: base v1_mlp_2m + compact Gaussians + experts: 60.1% at lesson 60, router 65.1%, no
  drawings kept, 28.8 drawings' worth per category.** The current system was 38.9% (router 42.8%) with 20 saved
  drawings per category; the retrain-everything network 50.4%.
- My two-base richer read-out does not help inside the Gaussian learner (57.8% at best, more memory). It only helped
  random-feature heads on the old base v1, whose last layer had collapsed; the projector bases fixed that.
- My 58.0% result costs far more memory: a 4096 x 4096 symmetric sum (8.39M numbers) + 4096 per category (1.23M) =
  9.62M numbers = 49,100 drawings' worth = **164 per category**; with the seeded random layer counted (1280 x 4096 =
  5.24M) and the second base's 240k weights, 257 per category. In the browser it would also run two bases per drawing
  (about 2 x 40-66 ms) and a 4096 Cholesky solve per lesson (tens of seconds in plain JS). At equal memory the compact
  Gaussians win by several points.
- Shrinkage, redone on validation rows only (learn rows 0-1099, score 1100-1199, look-alike, mean of lessons 10/30/60,
  `val_lda.py`): flat between 1e-4 and 3e-3 (68.59 vs 68.56), 1e-4 picked. Test with 1e-4: 57.96% at lesson 60,
  same as before (58.0%).

## Router-stream results before the combination (shared bench.py, seed 0, 0 saved drawings)

| Read-out | Head | Numbers kept | Look-alike 10 / 30 / 60 (router at 60) | Random 10 / 30 / 60 (router at 60) |
|---|---|---|---|---|
| base v1 (128) | ridge D=2048 (integrator reference) | 4.8M | 72.5 / 60.3 / 48.1 | 72.8 / 57.2 / 48.1 |
| base v1 (128) | Gaussian head D=2048 | 4.8M | 71.9 / 60.5 / 49.3 (56.7) | 72.2 / 57.2 / 49.3 (50.1) |
| v1 multi (640) | ridge D=6144 | 39.6M | 77.1 / 67.0 / 55.3 (62.2) | 77.5 / 63.9 / 55.3 (56.1) |
| v1 multi (640) | Gaussian head D=4096 | 18.0M | 75.7 / 65.5 / 54.7 (61.4) | 76.1 / 62.5 / 54.7 (55.4) |
| base v1b (128, base stream) | ridge D=4096 | 18.0M | 77.3 / 67.1 / 55.1 (62.0) | 77.4 / 63.8 / 55.1 (55.8) |
| base v1b (128) | Gaussian head D=4096 | 18.0M | 77.4 / 67.0 / 56.3 (63.1) | 76.9 / 64.0 / 56.3 (57.0) |
| v1b multi (640) | ridge D=4096 | 18.0M | 77.6 / 66.7 / 54.8 (61.9) | 77.4 / 63.4 / 54.8 (55.4) |
| v1b multi (640) | ridge D=6144 | 39.6M | 78.3 / 68.0 / 56.4 (63.3) | 77.9 / 64.8 / 56.4 (57.0) |
| v1 multi + v1b multi (1280) | ridge D=4096 | 18.0M | 78.4 / 68.1 / 56.5 (63.2) | 78.3 / 64.9 / 56.5 (57.2) |
| **v1 multi + v1b multi (1280)** | **Gaussian head D=4096** | **18.0M** | **78.2 / 68.3 / 58.0 (64.4)** | **78.0 / 65.1 / 58.0 (58.6)** |

Reference points at lesson 60: current router + experts on 20 saved drawings 38.9 / 29.8 (router 42.8 / 28.2); network
trained on the saved drawings only 36.2 / 36.3; big network retrained on everything 50.4 / 50.3.

"Gaussian head" = `stats_lda.py`: from the same running sums as ridge, the within-category scatter of the random features
and each category's mean give an equal-prior Gaussian classifier. It adds about 1 point over ridge at lesson 60 and
nothing at lesson 10. Two bases = the old base v1 and the base stream's v1b, each read out with "multi", concatenated
(2x compute per drawing).

## What won (first part of the night)

**Closed-form ridge head on random features, over a richer read-out of the same frozen base.**

1. Read-out ("multi", 640 numbers): instead of only the mean of the base's last layer (128 numbers), take the mean and
   the max of each of its last three layers. Same frozen base, no retraining; normalised with statistics from the 45
   base categories only. `featx.py` writes it.
2. Random features: a fixed random projection to D numbers (D = 6144 or 4096) followed by ReLU.
3. Memory: the D x D sum of feature outer products plus one D-long sum per category. Fixed size (it does not grow with
   lessons except one column per category). No drawings are kept.
4. After each lesson, solve one ridge regression in closed form (one D x D Cholesky solve, 1-4 s on CPU). The result is
   exactly what training this head on every drawing ever seen would give, so it cannot forget and order does not matter.
5. Routing: category scores -> probabilities -> summed within each lesson. Router and namer are the same head.

The technique family is known (RanPAC, NeurIPS 2023; analytic continual learning, ACIL 2022); the integrator found it
first at D = 2048. What this stream adds: it is the best router of everything tried, wider is better, the richer
read-out adds 3 points, and experts on top do not help (below).

## First headline table (shared bench.py, seed 0)

| Method | Saved drawings | Look-alike 10 / 30 / 60 | Random 10 / 30 / 60 |
|---|---|---|---|
| Current router (MLP retrained on saved drawings) + experts, overall | 20/cat | 64.0 / 51.1 / 38.9 | 57.5 / 40.0 / 29.8 |
| same, router alone | 20/cat | 74.4 / 56.8 / 42.8 | 58.5 / 39.0 / 28.2 |
| same, overall | 5/cat | 58.6 / 43.2 / 32.2 | 44.4 / 28.8 / 21.8 |
| Big network retrained on all data (old ceiling) | all | 73.4 / 62.4 / 50.4* | – / – / 50.3* |
| Integrator reference: ridge, base read-out, D = 2048 | 0 | 72.5 / 60.3 / 48.1 | 72.8 / 57.2 / 48.1 |
| Ridge, base read-out, D = 6144 | 0 | 74.7 / 64.1 / 52.1 | 75.5 / 60.8 / 52.1 |
| **Ridge, multi read-out, D = 6144, overall** | **0** | **77.1 / 67.0 / 55.3** | **77.5 / 63.9 / 55.3** |
| **same, router alone** | **0** | **87.4 / 74.6 / 62.2** | **79.9 / 65.1 / 56.1** |
| Ridge, multi read-out, D = 4096, overall | 0 | – / – / 53.7 | (running) |

\* Big network at lesson 60 from the earlier proof-2 run (RESULTS.md, same lessons); at lessons 10 and 30 rerun tonight.
A bigger network (1024 wide, 8000 steps) on all data reached 74.5 / 65.8 at lessons 10 / 30, the same as the D = 6144
ridge on the base read-out, so on 128 base numbers the summary head is already at what a network trained on everything gets.
At lesson 60 both groupings hold the same 300 categories, so category accuracy is identical; only routing differs.

Within-lesson accuracy: experts told the right lesson are 82-84% right (look-alike) and 92% (random). The ridge head,
when its route is right, names the category about 89% of the time (look-alike), so it is already at least as good as
the experts inside a lesson.

## What did not win (all measured)

| Tried | Result |
|---|---|
| Class means only (nearest mean) | router 44.5% / 36.4% at lesson 60, worse than ridge |
| Shared-covariance Gaussians (LDA), base read-out | 40.4% category at 60 (multi read-out: 49.4%) |
| Per-class Gaussians (QDA, shrinkage 0.1) | router 54.4% / 47.4%, category 46.6% at 60 |
| Stand-in drawings sampled from per-class Gaussians, MLP trained on them | 68.7% at lesson 10 vs ridge 74.7% |
| Ridge + QDA scores mixed | no gain at any weight |
| Three 4096 random-feature heads averaged | 74.4% at lesson 10, below one 6144 head (74.7%) |
| Experts multiplied in on top of the ridge head (soft, top-3, hard) | at most +0.4 points |
| Router scores x expert confidence / two-stage top-3 with expert vote (on MLP or Gaussian routers) | below ridge alone |
| Per-lesson experts fine-tuned from the base on pixels (layer 4 or 3-4, 600 steps, flips and shifts) | 83% within lesson vs 85% for a small network on the multi read-out (6 lessons) |
| Teaching each drawing also mirrored and shifted | -0.1 to -0.8 points |
| Mirror averaging at quiz time | +0.4 to +0.7 points (not in the module; needs pixels) |
| 3x3 spatial grid read-out (1792 numbers) | 53.7% at 60, below the 640-number multi read-out |
| Plain ridge (no random features) on the grid read-out | 47.8% at 60 |
| sqrt (power) transform of the base read-out | +0.3 to +0.6 points |
| D = 10240 on the base read-out | +0.5 to +1.4 over 6144 |

## Why

- A router trained from scratch on a few saved drawings is a tiny-data classifier over a growing number of lessons, and
  look-alike lessons make it confuse neighbours. The ridge head instead uses every drawing of every lesson, once, through
  its running sums. Nothing is thrown away that matters to a linear head.
- Routing is no easier than naming here: grouping categories into lessons does not make lessons separable for any router
  (group accuracy tracks category accuracy). So the best router is simply the best category classifier summed per lesson.
- On a frozen base, the head is no longer the bottleneck (summary head = network trained on everything). What is left
  is what the base exposes. Reading more of it (max pooling, earlier layers) is the cheapest way to raise the ceiling.

## Memory (fair comparison, numbers stored after lesson 60)

| Method | Numbers kept | Overall at 60 (look-alike) |
|---|---|---|
| 20 saved drawings x 300 cats x 128 numbers | 0.77M | 38.9 (current system), 36.2 (saved-only network) |
| LDA on multi read-out (640 x 640 shared covariance + means) | 0.6M | 49.4 |
| Ridge D = 4096, multi | 18.0M | 53.7 |
| Ridge D = 6144, multi | 39.6M | 55.3 |
| All lesson training drawings (multi read-out) | 230M | |

Full frontier, look-alike, lesson 60 (category accuracy; `results/e5_*.jsonl`):

| Head | Numbers kept | v1 (128) | v1 multi (640) |
|---|---|---|---|
| nearest class mean | 0.04M / 0.19M | 35.3 | 31.0 |
| Gaussian (LDA) on the read-out itself | 0.05M / 0.6M | 40.4 | **49.9** |
| ridge D=1024 | 1.4M | 44.8 | 47.0 |
| ridge D=2048 | 4.8M | 48.1 | 50.5 |
| ridge D=4096 | 18.0M | 50.7 | 53.7 |

Gaussian on the multi read-out is the efficient point: less memory than 20 saved drawings per category, 10 points better
than any method that uses those saved drawings, and level with the big network retrained on everything.

## Few-shot teaching (a user teaches a category from a few drawings)

`exp7.py`: 50 lessons taught in full (1200 drawings per category), then 10 lessons with only 5 or 20 drawings per
category. v1 multi read-out, D = 2048, look-alike, test rows.

| Head | New categories, 5 drawings | New, 20 drawings | Old categories (5-shot run) |
|---|---|---|---|
| plain ridge (every drawing weighted the same) | 0.0% | 0.0% | 54.0% |
| ridge, each category weighted equally | 21.6% | 35.7% | 52.1% |
| ridge, equal weights, class-mean targets only | 34.1% | 42.9% | 35.0% |
| Gaussian head | 3.9% | 21.3% | 55.5% |
| Gaussian head + small-sample correction of its bias term | 28.8% | 41.8% | 26.8% |

Without equal weighting the summary head ignores a few-shot category completely: its rows are swamped by
categories with 240x more drawings. The app already weights categories equally (engine.js `w = REF_N / n`), which
is the right choice. Any further push toward new categories costs old ones about as much as it gains.

## App regime (150 teaching drawings per category, 18 lessons, 90 categories, look-alike, test rows; `exp8.py`)

| Read-out | ridge D=1024 | Gaussian D=1024 | ridge D=2048 | Gaussian D=2048 | Gaussian on read-out (no random features) |
|---|---|---|---|---|---|
| v1b (128) | 66.0 | 66.5 | 67.6 | 67.9 | 61.4 |
| v1b multi (640) | 63.8 | 65.5 | 66.6 | 67.4 | 65.5 |

With 150 drawings per category the 128 read-out is the better input (the integrator saw the same), and D = 2048 adds
about 1.6 points over 1024.

## Files

- `sf_pre.py`: wrapper running the mechanisms stream's statfuse on the shared bench (PRE=0 unchanged; PRE=1 skips the sqrt for pre-transformed features). `pca_feats.py`, `multinorm.py`: two-base sqrt+PCA features. `val_lda.py`: shrinkage on validation rows.
- `stats_lda.py`: the Gaussian head on random features, same interface and sums. Knobs `SL_D`, `SL_SHRINK`.
- `stats_router.py`: drop-in learner for `shared/bench.py` (`make(n, dim)`, learn / predict / route / memory_report,
  plus `combine()` for expert scores). Knobs: `SR_D`, `SR_LAM`, `SR_TAU`.
- `featx.py`: writes the multi read-out (`feats_multi.pt`, {category: (1500, 640)}). For the browser engine: the read-out is
  `[mean(c4), max(c4), mean(c3), max(c3), mean(c2), max(c2)]` after ReLU, where c2 is before its 2x2 max-pool, then
  `(x - mean) / std` with the base-category statistics in the file's normalisation.
- `js/multi_readout.js` + `export_multi.py` + `js/test_multi.js`: the multi read-out in plain JS (max diff vs PyTorch 5e-6,
  66 ms per drawing in node).
- `lib.py`, `exp1.py` ... `exp8.py`: the experiments above; `results/*.jsonl` and `results/stats_router_*.json`: raw output.

Rerun: `python3 featx.py` (needs the shared quickdraw files), then
`SR_D=6144 python3 bench.py stats_router.py --feats data/feats_multi.pt`.
