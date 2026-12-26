# VERIFIED: claimed wins, rerun independently with omnibench

Kept by the eval stream. Every number here was rerun by this stream with `eval/omnibench.py` (fixed lessons,
harness-chosen saved drawings, paired seeds, measured memory). A claim not listed here has not been checked yet.
Status: CONFIRMED (number reproduces within its interval, no leak found), PARTLY (reproduces with a caveat that
changes how it should be described), REJECTED (does not reproduce, or depends on a leak).

## Headline (read this first)

The one consistent table is `CONSISTENT_TABLE.md` (rebuild: `python3 consistent_table.py`). Same lessons, test rows,
3+ seeds, memory measured by the harness and shown as raw-drawing equivalents per category (numbers x 4 bytes / 784).

- **Fair winner so far: Gaussians + experts (mechanisms stream).** 54.4% (look-alike) / 54.0% (random) at lesson 60,
  holding 29 drawings' worth per category. Replay at the same memory: 42.5% (network on 44 saved feature rows/cat) and
  43.4% (the Dec 26 experts + router on 44 saved/cat). **+11 points at equal memory.** It sits 1.4 points under the
  properly trained retrain-everything ceiling (55.8%), not above it.
- **Best verified number tonight: Gaussians + experts on the newest base, 60.1% (look-alike) / 59.7% (random) at
  lesson 60**, 3 seeds each, 60.5% on validation rows, same 29 drawings' worth per category. Replay with the same
  memory on that base: 48.1% (network on 44 saved rows/cat) and 48.8% (Dec 26 experts + router). Ceiling on that base
  (network retrained on everything, seed 0): 61.6%. So it is within 1.5 points of retraining on everything while
  keeping no drawings.
- **Highest verified number: Gaussians + experts on the base stream's residual base (res_mlp), 63.3% (look-alike) /
  62.9% (random) at lesson 60**, 63.8% on validation rows, 29 drawings' worth per category. Replay at the same memory
  on that base: 51.6%. Ceiling there: 64.6% (mine, seed 0) to 66.0% (integrator's run); I count the higher one. Caveat: that base has 776k weights, about 3x v1's cost in the browser
  (~160 ms per drawing in node); v1_mlp_2m above is the same size and cost as v1.
- **Varied copies (4 per drawing, while learning and answering) add 1.2 points on the newest base (61.3% / 60.8%) and
  0.7 on the residual base (64.0% / 63.5%)**, same memory, 5x the base passes per answer. Given the same copies, the
  retrain-everything network rises too (63.5% on the newest base), so the gap to it is ~2 points, not 0.3.
- **App: 78.9% after 18 packs reproduces**, but its "same memory" replay rival holds ~64% of the learner's bytes, and the
  app also keeps an unused-by-default ridge matrix (~4.9 MB). See claim 8.
- **The old ceiling (50.4%) was under-trained.** Trained wider and longer (picked on validation rows) the network
  retrained on everything reaches **55.8% ± 0.2** at lesson 60 (7 runs). Any claim "beats retraining on everything"
  that used 50.4% has to be restated against 55.8% on the same features.
- **Statistics head (D=2048): real but not a memory win.** 48.1% with 97 drawings' worth per category; replay holding
  the same memory gets 48.4%. Its value is that it never grows and equals training on everything, not compression.
- **Ridge router on the richer read-out: 55.3%, but at 772 drawings' worth per category** (64% of the raw lesson
  drawings). Replay at that memory: 53.6% (2 seeds). Small fair margin (+1.7).
- **Newest base (v1_mlp_2m): +5.7 points for the statistics head** (53.8% test, 54.1% validation,
  vs 48.1% / 48.4% on v1), at the same size and browser cost. Clean: trained only on the 45 base categories.

## Claims

### 1. Integrator reference: random features (D=2048) + closed-form ridge head, no saved drawings: 48.1% at lesson 60. CONFIRMED
- Rerun: `omnibench.py shared/analytic_rf.py --full`, 5 seeds x 2 groupings, test rows.
- Lesson 60: 48.1% on every seed and both groupings (expected: the head equals ridge on all data, so order cannot matter).
  Lesson 30: 59.2 ± 1.8 (look-alike), 58.4 ± 2.0 (random). Lesson 10: 71.8 ± 2.6 / 74.2 ± 2.4.
- Validation rows (learn on 0-1099, score 1100-1199): 48.4% at lesson 60. No sign of tuning on test.
- Audit: 0 training rows copied, predictions do not depend on the test batch, 1.2 s per lesson flat.
- Caveat on memory: holds 5.7M numbers at the end (2048 x 2048 Gram matrix + per-category sums + head), the same as
  about 148 saved drawings per category. "Keeps no drawings" is true; "uses less memory than 20 saved drawings" is not.
  It does not grow with lessons except one column per category, which is the real advantage.
- Known technique (random-feature ridge / analytic continual learning), as the integrator says.

### 2. App engine (integrator, used by the UI): 68.4% after 18 lessons vs 8.2% for the ordinary network. CONFIRMED
- Rerun: `node integrator/test_engine.js`. Reproduces exactly: 68.4% vs 8.2% after 18 packs (90 categories); 61.3% after 1.
- Leak check: teach features come from rows 0-1199, quiz drawings from rows 1200-1499 (`export_app.py`); pack
  categories are all lesson categories, none from the base's 45.
- Caveat: the "ordinary network" learns only from the newest lesson (150 steps), so 8.2% is what forgetting looks
  like, not a strong rival. On the shared benchmark the fair rivals are the plain network practising on saved drawings
  and the network trained on saved drawings only (see the baseline table). Also: the first pack's accuracy falls from
  61% to 41% as look-alike categories arrive later; that is crowding, not forgetting (the head equals training on all).

### 3. Base stream: base v1 retrained on 30k drawings per base category with an MLP projector head: 52.2% vs 48.1%. CONFIRMED
- Their caveat: the base was picked among ~7 candidates on test rows. So I checked on the validation rows, which played
  no part in their choice: analytic head at lesson 60 = **52.6% (new base) vs 48.4% (base v1)**, +4.2, same on all 5 seeds.
- Leak check: training code (`base/src/lib.py`, `train.py`) loads only the 45 base categories from `split.json`;
  feature normalisation measured on base categories. Features file has all 300 lesson categories, 1500 rows each.
- Test-row rerun with 5 seeds: 52.2% at lesson 60 on every seed (look-alike @30: see CONSISTENT_TABLE.md).

### 4. Base stream: newest base v1_mlp_2m (projector head, trained twice as long): 53.8% vs 48.1%. CONFIRMED
- Leak check: config in the weights file says real=True, synth=[], 45 base categories only (`train.py` loads only
  `split.json` "base"); base and lesson category lists do not overlap; I recomputed features from the saved weights
  with the repo's Base class and they match the shared features file (max difference 0.001, float16 rounding).
- Rerun, statistics head D=2048: test 53.8% at lesson 60 on 3 seeds x 2 groupings; validation rows 54.1% (v1: 48.4%).
- Same size (240k weights) and same browser cost as v1, per the base stream's node check.

### 5. Router stream: ridge router on a richer read-out (640 numbers), D=6144, no saved drawings: 55.3%. CONFIRMED, memory caveat
- Rerun: I rebuilt the 640-number read-out myself from base v1 (normalisation from base categories only, as in their
  `featx.py`), then `omnibench.py stats_router.py --feats feats_multi.pt`, seeds 0-2 x 2 groupings: **55.3% at lesson 60
  in all 6 runs**; router right 62% (look-alike) / 56% (random). Validation rows: 55.5%. So D and lambda were not tuned
  to the test rows in any way that matters.
- Audit: no training rows kept, predictions independent of the test batch, fixed cost per lesson.
- Memory: 45.4M numbers at lesson 60 (6144 x 6144 sums + per-category sums + head + random layer) = **772 raw drawings'
  worth per category**, 64% of the raw lesson drawings. Fixed size as lessons grow, but not small.
- Equal memory: a network trained on 236 saved read-out rows per category (same numbers) gets 53.6% (2 seeds).
  Fair margin +1.7 points.
- "Beats retraining on everything (50.4%)" is not supported: that ceiling was under-trained. On the plain 128 numbers the
  tuned ceiling is 55.8%; the ceiling on the 640-number read-out is running.

### 6. Mechanisms stream: compact Gaussians per category + frozen per-lesson experts: 54.5% / 54.0%. CONFIRMED, fair at equal memory
- Rerun: `omnibench.py statfuse.py` (their file, default settings), seeds 0-2 x 2 groupings: **54.4% ± 0.1 look-alike,
  54.0% random at lesson 60**; lesson 30: 63.3% / 62.9%. Validation rows: 54.8%.
- Leak check: per-category means and 16 main directions computed from the lesson's own training rows; experts trained
  on the lesson's rows only; no statistics head (no Gram matrix) in the default; the square-root transform undoes the
  base-category normalisation only. No training rows kept (after fixing a rare false alarm in my detector, every run is
  clean), predictions independent of the test batch, flat cost per lesson.
- Memory: 1.70M numbers (0.67M Gaussians + 1.03M expert weights) = **29 raw drawings' worth per category**.
- Equal memory: network on 44 saved feature rows/cat 42.5%; Dec 26 experts + router on 44 saved/cat 43.4%. **+11 points.**
- Ceiling: 1.4 points under the tuned retrain-everything network (55.8%). Their "+4 over retrain-everything" used the
  old 50.4%; their own end-to-end ceiling (55.5%) agrees with mine.
- Known family (per-category Gaussians with shrinkage and power transform; spiked covariances), as their findings say.
  The fusion with frozen per-lesson experts and the compact version at this memory is the part measured here.

### 6b. Gaussians + experts on the newest base (v1_mlp_2m). CONFIRMED, fair at equal memory
- Rerun with `SF_NORM_PATH` set to that base's normalisation: **60.1% ± 0.1 look-alike, 59.7% random at lesson 60**
  (3 seeds each); lesson 30: 68.3% / 68.2%. Validation rows (seed 0): 60.5%.
- Equal memory on the same base: network on 44 saved rows/cat 48.1% (3 seeds), Dec 26 experts + router 48.8% (seed 0).
- Ceiling on the same base (retrained on everything, 1024 wide, seed 0): 61.6%.

### 6c. Residual base res_mlp (base stream) and Gaussians + experts on it. CONFIRMED, bigger base
- Leak check: config real=True, synth=[], base categories only; 776,288 weights (the base stream's findings say so);
  I rebuilt features from the saved weights with their ResBase class and they match the shared file (max diff 0.0009).
- Statistics head D=2048: 57.6% at lesson 60 (4 runs). Gaussians + experts: **63.3% ± 0.1 look-alike, 62.9% random**
  (3 seeds each), lesson 30 71.1% / 71.0%; validation rows 63.8%.
- Equal memory (network on 44 saved rows/cat): 51.6% (3 seeds). Ceiling (retrained on everything, seed 0): 64.6%.

### 6d. Ridge router (D=6144) on the plain 128 numbers of base v1: 52.1%. CONFIRMED
- 6 runs, 52.1% at lesson 60. Memory ~718 drawings' worth per category; the tuned ceiling on the same numbers is 55.8%
  and replay at that memory would keep most of the data, so this is not a fair memory win.

### 8. Final app (integrator): residual base + Gaussians + experts, 78.9% after 18 packs vs replay 70.0% vs ordinary 7.8%. CONFIRMED, memory caveat
- Rerun: `node integrator/test_engine.js` with the current app data (residual base): 78.9% after 18 packs (90
  categories), ordinary network 7.8%; first pack falls 51% -> 47% as look-alike packs arrive (crowding, not forgetting).
- Memory as the app counts it: Gaussians + experts 1.07M numbers (5,468 drawings' worth, ~61 per category with only
  90 categories). The replay rival keeps 60 saved feature rows per category = 5,400 rows x 128 numbers = 0.69M numbers.
  So the rival holds about 64% of the learner's bytes, not the same memory; equal bytes would be ~93 rows per category.
- The engine also keeps the ridge head's 1024 x 1024 sums (float64, ~4.9 MB) for the switchable "ridge" view. The
  default head does not use them, but they are held; either drop them in the shipped app or count them.
- The benchmark answers the fairness question properly: at equal memory on the residual base the margin is 63.3% vs
  51.6% (+11.7), so the app's direction is right even if its rival is slightly smaller.
- Integrator's ceiling on the residual features (66.0%) is higher than mine (64.6%); the verified table uses 66.0%.

### 9. Four very different skills (digits, clothing, doodles, spoken digits), residual base + Gaussians + experts: 92.7%. CONFIRMED
- Independent script `verify/skills_check.py` (features rebuilt from the residual base's weights, statfuse defaults,
  one lesson of 10 categories per skill, the proof-3 test rows): 98.8 / 92.6 / 93.1 / **92.7%** after 1-4 skills;
  per skill at the end 98.8 / 86.0 / 94.6 / 81.3. Nothing from earlier skills is lost.
- Ceiling (network on all four skills' training rows): 92.6% in my run, 93.0-93.2% in the integrator's. So it matches
  retraining on everything, within about half a point. No saved drawings; settings were picked on doodles, not here.

### 10. Mechanisms: varied copies (4 per drawing, learn and answer) + lesson-level term, newest base: 61.3% / 60.8%. CONFIRMED, but the like-for-like gap to the ceiling is 2.2 points, not 0.3
- My own varied-copy features (`verify/aug/make_aug.py`: same recipe as theirs, my own random draws; view 0 equals the
  base features exactly), their statfuse unchanged, wrapper `verify/aug/statfuse_aug.py` (weights 0.5/2/0.5 as they
  picked on validation rows). Lesson 60: **61.3% look-alike, 60.8% random** (3 seeds each; 61.9% on validation rows), matching their claim.
- Memory unchanged: copies exist only while a lesson is present and while answering; 29 drawings' worth per category.
  Cost: 5 base passes per answer (5x the browser time per drawing).
- Like for like: the ceiling given the same copies (keeps every drawing's 5 views, 1024-wide network, answers by
  averaging over 5 views, seed 0) reaches **63.5%**, not 61.6%. So the learner is 2.2 points under retraining on
  everything with the same trick, not 0.3.
- Same-memory replay given the same copies (29 saved drawings per category, all 5 views, averaged answers): **48.4%**
  (3 seeds). The learner's margin at equal memory is +12.9 points, so the copies help the learner more than replay.

### 10b. Varied copies on the residual base (res_mlp). CONFIRMED
- Same check, my own varied-copy features from the residual base (view 0 equals its features exactly).
- Learner: **64.0% look-alike, 63.5% random at lesson 60** (3 seeds each); validation rows 64.3%. Without copies it
  was 63.3% / 62.9%, so copies add about 0.7 points here (vs 1.2 on the newest base).
- Same-memory replay with the same copies (29 saved drawings per category): 50.6% (3 seeds: 50.3/51.1/50.5). +13.4.
- Ceiling with the same copies (my recipe, seed 0): 65.7%. The integrator's ceiling on these features WITHOUT copies
  was 66.0%, so my recipe runs a little low on this base; the honest statement is "at least 2 points under retraining
  on everything with the same trick".

### 11. Few-shot teaching (each lesson brings only 5 or 10 drawings per category, as when a person teaches in the app)
Residual base, look-alike lessons, test rows, lesson 60, 3 seeds (`omnibench.py --shots 5|10`):

| Method | 5 drawings/cat | 10 drawings/cat |
|---|---|---|
| Gaussians + experts (keeps no drawings) | 32.9 | 41.0 |
| Network on all the drawings it was shown (keeps 5 or 10 per category, less memory than the Gaussians) | 33.6 | 40.4 |
| Retrain on everything (ceiling; here "everything" is just those 5 or 10) | 35.0 | 41.8 |
| Statistics head D=2048 | 31.1 | 39.1 |

With so few drawings, keeping them all is cheap (5 x 128 numbers per category, less than the Gaussians' 2,192), and it
does as well or better. The learner's advantage is for lessons with many drawings; for a person teaching a handful,
it is level with simply keeping them. The app should not claim an edge there.

### 12. Base stream's last two bases: res_mlp_3m and res_big_3m (Dec 26, ~13:40 UTC). CONFIRMED
- Leak check: both configs say real=True, synth=[]; `train.py` loads only the 45 base categories; I rebuilt features
  from the saved weights with their ResBase class and they match the shared files (max diff 0.0009).
- Gaussians + experts, test rows, lesson 60, 3 seeds each:
  - res_mlp_3m: **64.3% look-alike / 63.8% random** (res_mlp: 63.3 / 62.9, so +1.0). Same-memory replay (44 saved
    rows/cat): 52.8%. Ceiling (my recipe, seed 0): 65.2%. Memory 29 drawings' worth per category.
  - res_big_3m: **65.3% / 64.7%** (+2.0 over res_mlp). Same-memory replay (44 saved rows of 160 numbers/cat): 53.4%.
    Ceiling (seed 0): 65.8%. Memory 36 drawings' worth per category (160 numbers per drawing).
- Browser cost, the app's own graph runner in Node (`verify/jscost/time_bases.js`, 40 drawings, idle machine):
  res_mlp ~145 ms, **res_mlp_3m ~140-146 ms (same)**, **res_big_3m ~205 ms (about 1.4x)** per drawing; all match
  PyTorch to within 0.003.
- Verdict for the app: res_mlp_3m is a free upgrade (+1.0 point at the same cost and memory). res_big_3m adds one more
  point for 1.4x the time per drawing and 25% more memory.
- Caveat on my ceilings: on res_mlp the integrator's ceiling recipe gave 66.0% vs my 64.6%, so mine may run ~1 point
  low on these bases; the learner is within about 1-2 points of retraining on everything either way.

### 7. Landscape stream
- Retracted its own "grow the features" wins after finding their stored generators were as big as the raw data. Its
  equal-memory table agrees with the checks here. Nothing left to verify as a win.



## Leak and fairness notes

- Validation split: rows 1100-1199 of each category. Anything tuned (steps, lambda, width, shrinkage, thresholds)
  must be picked on `--split val`. Picking on test rows, even on lesson 1 only, counts as tuning on test.
- Memory: a fixed-size summary (a D x D matrix) is allowed, but it is counted and reported next to saved-drawing
  replay holding the same amount of numbers. At 300 categories and 128 numbers per drawing: k=20 replay is
  768k numbers, k=100 is 3.84M, a D=2048 Gram matrix is 4.2M, D=4096 is 16.8M, D=6144 is 37.7M (all 360k lesson
  training rows are 46M numbers).
