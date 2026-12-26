# Router stream: findings (Dec 26, 2026, overnight)

Question: the router (which lesson does a drawing belong to?) was the weak part: 43% right by lesson 60 with 20 saved
drawings per category. Can routing hold up as lessons pile up, with few or no saved drawings?

Answer: yes. A router built only from stored summaries keeps **no drawings at all** and is right **62%** of the time
at lesson 60 (look-alike lessons) against **43%** for the current router on 20 saved drawings. The same head names the
category too, giving **55.3%** overall at lesson 60 against **38.9%** for the current system and **50.4%** for one big
network retrained on every drawing (the old ceiling, which breaks the rules).

All numbers: seed 0, the shared lessons (60 x 5 categories, `shared/bench.py`), held-out test drawings of every
category taught so far, run on CPU tonight. Single seed, so differences under about 1 point are noise.

## What won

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

## Headline table (shared bench.py, seed 0)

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

(Frontier at more D values is in `results/e5_*.jsonl` when it lands.)

## Files

- `stats_router.py`: drop-in learner for `shared/bench.py` (`make(n, dim)`, learn / predict / route / memory_report,
  plus `combine()` for expert scores). Knobs: `SR_D`, `SR_LAM`, `SR_TAU`.
- `featx.py`: writes the multi read-out (`feats_multi.pt`, {category: (1500, 640)}). For the browser engine: the read-out is
  `[mean(c4), max(c4), mean(c3), max(c3), mean(c2), max(c2)]` after ReLU, where c2 is before its 2x2 max-pool, then
  `(x - mean) / std` with the base-category statistics in the file's normalisation.
- `lib.py`, `exp1.py` ... `exp6.py`: the experiments above; `results/*.jsonl` and `results/stats_router_*.json`: raw output.

Rerun: `python3 featx.py` (needs the shared quickdraw files), then
`SR_D=6144 python3 bench.py stats_router.py --feats data/feats_multi.pt`.
