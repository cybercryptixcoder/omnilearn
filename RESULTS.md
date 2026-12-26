# Results (Dec 26, 2026, overnight build, CPU only)

All numbers are real runs. Accuracy is measured on held-out test drawings (rows 1200-1499) of every category taught so far.
The lesson-by-lesson benchmark is `bench/bench.py` (60 lessons x 5 of the 300 Quick, Draw! lesson categories, look-alike and
random groupings, same lessons as the first proof of concept). The eval stream re-ran every headline claim independently
with its own harness (paired seeds, harness-measured memory, leak checks); its full table is copied in
`docs/night/eval-CONSISTENT_TABLE.md` and `docs/night/eval-VERIFIED.md` and summarised below. Settings were picked on validation rows
(1100-1199), never on test rows, except where marked.

**Memory** is counted as every number a learner keeps (summaries, saved drawings, weights) x 4 bytes, expressed as raw
28x28 drawings' worth (784 bytes each) per category.

## Proof 2: 60 lessons, 300 categories (verified, lesson 60 = all 300 categories)

| Method | Look-alike @30 | Look-alike @60 | Random @60 | Memory (drawings/category) |
|---|---|---|---|---|
| **omnilearn: per-category Gaussians + frozen lesson experts, residual base (final)** | **71.1 ± 4.0** | **63.3 ± 0.1** | **62.9** | **29**, no drawings kept |
| One network retrained on every drawing at once, residual base (ceiling, breaks the rules) | 73.1 | 64.6 (eval) / 66.0 (mine) | – | keeps everything |
| Network trained on 44 saved drawings per category (same memory), residual base | 60.2 ± 4.1 | 51.6 ± 0.2 | – | 31 |
| omnilearn + 4 varied copies per drawing while learning and answering, residual base (5x base passes per answer; not in the app) | – | 64.0 | 63.5 | 29 |
| Network on 29 saved drawings per category with the same varied copies (same memory), residual base | – | 50.6 | – | 29 |
| Retrained on everything with the same varied copies, residual base (ceiling) | – | 65.7 | – | keeps everything |
| Closed-form memory (D=2048 + ridge), residual base | 67.8 ± 4.5 | 57.6 | 57.6 | 97 |
| omnilearn, v1-size base (same cost as the first base) | 68.3 ± 4.7 | 60.1 ± 0.1 | 59.7 | 29 |
| Network trained on 44 saved drawings per category (same memory), v1-size base | 57.2 ± 5.4 | 48.1 ± 0.3 | – | 31 |
| Old experts + router on 44 saved drawings per category, v1-size base | 60.1 | 48.8 | – | 47 |
| Closed-form memory (random features D=2048 + ridge), v1-size base | 64.6 ± 5.2 | 53.8 | 53.8 | 97 |
| Retrained on everything, v1-size base (tuned ceiling) | 70.8 | 61.6 | – | 797 (keeps everything) |
| First base: omnilearn | 63.3 ± 5.0 | 54.4 ± 0.1 | 54.0 | 29 |
| First base: old system (experts + router, 20 saved/category), the starting point tonight | 50.7 ± 5.2 | 40.3 ± 0.7 | 34.1 ± 0.4 | 32 |
| First base: retrained on everything (tuned ceiling) | 64.9 ± 2.6 | 55.8 ± 0.2 | 55.8 | 797 |

All rows are the eval stream's verified means over seeds and groupings (± = 95% interval over seeds), except the second
residual-base ceiling (66.0, my own run: 1024-wide network, 12,000 steps, cosine schedule) which shows the ceiling depends
on how hard it is trained.

What it says:
- Under the rules (data thrown away after each lesson, fixed cost per update), omnilearn is **1.5 points under retraining
  on everything** on the v1-size base and **1.3 to 2.7 points under** on the residual base at lesson 60 (depending on how hard the ceiling is trained), while keeping no
  drawings and about 29 drawings' worth of numbers per category. A stronger base helps both, retraining slightly more.
- At the **same memory**, keeping saved drawings instead gives 48.1% (v1-size base) and 51.6% (residual base): summaries plus experts beat replay by about 12 points.
- From the starting point tonight (40.3% / 34.1%), lesson 60 accuracy rose by 23-29 points: about 14 from replacing the
  retrained router with per-category Gaussians, about 9 from the stronger base.
- It does not beat retraining on everything. The closed-form memory exactly equals training its own head on everything,
  but that head is weaker than a trained network.

Seed-0 curves for the final learner (look-alike): 91.9, 78.7, 77.6, 72.7, 69.8, 65.9, 63.1, 60.1 after lessons
1, 5, 10, 20, 30, 40, 50, 60 (`bench/results/final_statfuse_v1mlp2m_both_seed0.txt`). Cost per lesson ~0.5 s, flat.

## Teaching from only a few drawings (eval stream, residual base, look-alike, lesson 60, 3 seeds)

| Method | 5 drawings per category | 10 drawings per category |
|---|---|---|
| omnilearn (keeps no drawings) | 32.9 | 41.0 |
| Network on all the drawings it was shown (keeps 5 or 10 per category, less memory than omnilearn) | 33.6 | 40.4 |
| Retrained on everything (ceiling) | 35.0 | 41.8 |

With only a handful of drawings per category, keeping them is cheaper than the summaries and does as well. omnilearn's
advantage is for lessons with many drawings, so the app makes no claim of an edge for your own few-drawing lessons.

## Proof 3: four very different skills (handwritten digits, clothing photos, doodles, spoken digits)

| Method | After all four skills | Per skill |
|---|---|---|
| **omnilearn (final learner, residual base, no examples kept)** | **92.7%** | 98.8 / 86.0 / 94.6 / 81.3 |
| One network retrained on all four at once, same features (breaks the rules) | 93.2% | 98.4 / 87.9 / 94.3 / 80.7 |
| omnilearn on the v1-size base / its ceiling | 92.2% / 93.0% | |
| Closed-form memory on a richer read-out (640 numbers, D=4096), previous base | 93.3% | its own ceiling: 93.3% |
| Old system (experts + router, 20 saved per category), first base | 84.0% | 94.5 / 76.0 / 84.1 / 59.7 |
| Ordinary network, newest skill only | 3.5% | forgets everything older |

(Overall accuracy over all test examples; the earlier RESULTS averaged per skill, which gives lower numbers for the old system: 78.5%.)

## Proof 1: the app, in the browser

Engine `app/engine.js` on `app/app_data.js` (18 packs x 5 categories, 150 teaching drawings each, 30 held-out quiz
drawings each), run with Node on the page's own code (`node app/test_engine.js`):

| After packs | 1 | 3 | 6 | 12 | 18 (90 categories) |
|---|---|---|---|---|---|
| omnilearn (Gaussians + experts, residual base) | 69.3 | 70.0 | 78.2 | 80.0 | **78.9** |
| Network with 93 saved drawing features per category (same number of stored numbers: 1.07M each) | 64.7 | 68.7 | 73.9 | 71.7 | 71.9 |
| Ordinary network (newest lesson only) | 63.3 | 27.6 | 20.9 | 11.6 | 7.8 |

Teaching five new shapes from 5 of your own (synthetic, hand-wobbled) drawings each: all recognised on fresh drawings,
pack accuracy unchanged (78.9 -> 78.9). The closed-form ridge memory (a 1024 x 1024 matrix, ~4.9 MB) is no
longer held by default in the app (`load(data, { ridge: true })` turns it back on for comparison); it was never part of
omnilearn's memory and the numbers above do not change without it. Caveat: the app's regularisation and confidence settings were picked on these
same quiz drawings, so app numbers are slightly optimistic; the benchmark above is the clean comparison.
About 2 s per lesson in the browser, 2 ms per answer once the base has read the drawing, 90-140 ms per drawing for the residual base (Node, laptop CPU).

## What else was tried tonight

| Idea | Result |
|---|---|
| Closed-form ridge memory on random features (first find, D=2048 / 4096) | 48.1 / 50.7 at lesson 60, first base, no drawings |
| Richer read-out (mean + max of the last three layers) + D=6144 ridge | 55.3 first base, 56.4 previous base; 772 drawings' worth per category |
| Replaying old categories from saved averages into a trained network | worse (69 vs 73 at lesson 10) |
| Base co-trained on 1,623 Omniglot characters | +1.9 points; less than the projection-layer trick (+4.1) |
| Ridge memory added on top of Gaussians + experts | no gain |
| Base that keeps adapting, with its statistics carried along (mechanisms stream) | +1.3 at lesson 30, transport error grows |
| Flip averaging at quiz time | +0.4 to +0.9 |
| Two bases side by side (v1-size + Omniglot base), Gaussians + experts | 62.8%, but its own ceiling is 65.2%; dropped |

## Known methods, honestly

Per-category Gaussians with shrinkage and a power transform: FeCAM (NeurIPS 2023). Random-feature closed-form heads: RanPAC
(NeurIPS 2023), analytic continual learning (ACIL 2022). Projection layer during base training: Wang et al. 2022.
What is ours: the compact 16-direction version fused with frozen per-lesson experts, measured at equal memory on this
setup, the stronger browser-sized base, and the whole thing running live in a browser.
