# IDEAS.md — landscape research for omnilearn (overnight Dec 26, 2026)

Written by the landscape stream. Ranked by expected gain on OUR setup (frozen 128-d base, 60 lessons x 5 Quick, Draw!
categories, router = bottleneck). Every card says what to implement, what the source reports, what I measured on our
own cached features (where I could), and the pitfalls. Updated through the night; newest at the top of each card.

Quick-check code: `exp/stats_router.py` (uses cl-poc/src, reproduces long_run.py's exact lesson order, seed 0).
Results: `exp/lookalike.log`, `exp/random.log`, `exp/stats_*.json`.
Each logged entry is `[whole-classifier acc, router acc, router-group-prob x expert, class-prob x expert]`.

---

## TL;DR (read this first)

> **CORRECTION (10:00 UTC):** the 16-component full-covariance mixture stores ~134k numbers per class, about the
> size of the class's raw training features (154k). The 4-component one stores ~33k (~260 saved rows' worth). So the
> growth results below are NOT a "no saved data" win. Equal-memory runs (FINDINGS.md §0): growth is not a fair win;
> a bigger fixed random projection beats it per number stored. Card 6 is closed.
> Also per eval's accounting, an 8192x8192 Gram matrix holds more numbers than all lesson training features; fair
> claims use D<=2048-4096.

1. **Stop training the router. Make it closed-form from sufficient statistics (RanPAC / KLDA style).**
   Lift base features with a frozen random ReLU projection (128 -> 4096), keep only a running Gram matrix
   G = sum h h^T (4096x4096) and per-class sums. Classifier = ridge `W = (G + lam I)^-1 S`. Stores ZERO examples,
   cost per lesson is fixed (add 5 classes' stats + one 4096 solve), exactly order-invariant, never forgets.
   **Measured on our features, no saved drawings at all:**
   - lookalike: lesson 5 = 76.1% whole-classifier (big retrain-everything model 75.3%), router 87.3% (ours 77.1%);
     lesson 10 = 73.7% (big 73.3%), router 85.2% (ours 73.9%).
   - random: lesson 5 = 78.8% (big 78.8%); lesson 10 = 74.2% (big 74.3%), router 76.8% (ours 57.8%).
   - lookalike lesson 20 = 67.0% (big 67.0%), lesson 30 = 62.8% (big 62.4%; current experts+router 52.1%,
     saved-only 46.5%), router 71.1% (current router 57.0%).
   - random lesson 20 = 65.4% (big 65.1%), lesson 30 = 59.3% (big 59.1%; saved-only 44.3%).
   - **LESSON 60 (all 300 categories), zero saved drawings:**
     - random groups, M=4096: **50.8%** (big retrain-everything model 50.3%, saved-only 36.3%, current
       experts+router 33.3%); router 51.6% (current 28.3%).
     - lookalike groups, M=8192: **53.1%** (big model 50.4%, saved-only 36.2%, current experts+router 39.9%);
       router 59.8% (current 42.6%). At lesson 30: 64.9% (big 62.4%).
   - Bigger projection helps (lookalike lesson 30: M=4096 62.8% -> M=8192 64.9%); lam does not matter (3-100).
     M=16384 queued (exp/sweep_lookalike_16384.log).
   - It tracks or beats the retrain-everything big model at every checkpoint while storing zero drawings.
2. Use the statistics head as BOTH router and as a voter: final = class-prob(stats head) x expert-prob. (column 4).
3. Next level (where the frontier stops): the frozen base caps everyone at ~50% by lesson 60. The open seat is
   **growing the representation while keeping the closed-form head consistent** — Card 6. Measured: each expert's
   hidden layer becomes a new feature block; old classes live on only as a 4-component Gaussian mixture at the frozen
   base layer; head rebuilt from real newest-lesson data + mixture samples. Lesson 60: +5 points over no growth, +2
   over the exact frozen head at the same size (50.1 vs 48.0 lookalike, 50.0 vs 48.0 random); with a 16-component
   mixture 51.4 (lookalike), above the big retrain-everything model (50.4). Gain grows with lessons.
   Naive mixing of exact and sampled statistics collapses the head (non-PSD Gram) — don't do that.

---

## Card 1 — Closed-form random-feature ridge / LDA head (RanPAC, KLDA, analytic CL)   [PRIORITY 1, measured]

**What it is.** Frozen features x (128-d, already normalised). Frozen random map h = ReLU(x W), W ~ N(0, 1/128),
M = 4096 (try 8192, 16384). Keep G = sum over all training samples of h h^T and S_c = sum of h for class c.
Ridge: W_out = (G + lam I)^-1 [S_1 .. S_C]; score_c = h(x) . W_out[:, c]. LDA variant: shared within-class
covariance Sw = (G - sum_c n_c mu_c mu_c^T)/N, score = x^T Sw^-1 mu_c - 1/2 mu_c^T Sw^-1 mu_c.
No gradient steps, no saved examples. Lesson update = add 5 classes to G and S, re-solve (O(M^3) once, ~seconds).

**Source numbers.**
- RanPAC (McDonnell et al., NeurIPS 2023, arXiv 2307.02251): final error reduced 10-62% vs prior pre-trained-model
  CIL methods on 7 benchmarks, no rehearsal; M=10,000; RP+ReLU beats NCM and joint linear probe; nonlinearity is
  essential (linear RP gives nothing); Gram-inverse decorrelation is what fixes prototype correlation.
- KLDA (Momeni, Liu et al., AAAI 2025, arXiv 2412.15571): RBF random Fourier features D=5000 + LDA with shared
  covariance; matches or beats joint fine-tuning on 4 text CIL benchmarks (e.g. CLINC 95.9 vs joint 95.3);
  ensemble of 5 random draws (KLDA-E) adds ~1 point. NCM is 10-20 points worse.
- Analytic CL line (ACIL NeurIPS 2022, GKEAL, DS-AL): recursive least squares; provably identical to joint
  training of the head.

**Ours (measured, see TL;DR).** ReLU random projection clearly beats RFF and plain linear LDA on our 128-d base
(+10 points over linear at lesson 5). Smaller lam is better in the range tried (100 > 1e3 > 1e4) -> try lam in
{1, 10, 30, 100}. RFF bandwidth sigma=8 was probably wrong (RFF lost to ReLU RP) -> not worth chasing first.

**Pitfalls.** Use float64 for G and the solve. Ridge scores are not probabilities: calibrate (I divided by the
score std and multiplied by 3 before softmax; better: fit one temperature on the current lesson's data, which is
allowed). Memory: G is M^2 (4096 -> 134 MB in float64, 16384 -> 2 GB). Browser demo: M=1024-2048 is feasible in JS
(Cholesky of 2048^2 in JS ~1-2 s).

**Sweep result (exp/sweep.py, lesson 30 lookalike, M=4096):** lam from 3 to 100 changes nothing (62.7-62.9%); a
3-draw ensemble adds +0.2. The head is saturated: from here the frozen base is the limit, not the head.

**Run tonight.** (a) lam sweep {1,10,30,100}, M in {4096, 8192, 16384}; (b) ensemble of 3-5 random W's (KLDA-E);
(c) report router accuracy + whole-classifier + combination with experts at lessons 30 and 60, both groupings.

---

## Card 2 — Combine the statistics head with the frozen experts (product of experts)   [PRIORITY 1]

**What.** P(class | x) ∝ P_stats(class | x) x P_expert(class | x, its lesson). Our column 4. Also try the hierarchical
form P(lesson) from summing the stats head's class probs over the lesson, times the expert (column 3).
At lesson 5-10 the product gave +0-1 point over the stats head alone; experts' 82-93% within-lesson accuracy should
matter more once the stats head's within-lesson discrimination degrades at high class counts (check lesson 60).
Tune a weight: log P = a log P_stats + (1-a) log P_expert, choose a on the newest lesson only (allowed).

**Source.** TPL (Lin et al., ICLR 2024, arXiv 2309.15048): P(y|x) = P(y|x, task) x P(task|x), task score = energy
composition of max-logit and a likelihood ratio (Mahalanobis in-task + kNN distance to other tasks' replay); +12.8
points average over the HAT baseline it builds on (63.4 -> 76.2 last accuracy over 5 benchmarks). Kim et al.
(NeurIPS 2022) prove CIL accuracy = within-task x task-prediction and task-prediction ~ OOD detection.

---

## Card 3 — Per-class Gaussian (FeCAM / QDA with shrinkage) as router   [PRIORITY 2]

**What.** Store mean + covariance per class in the 128-d base space (128x128 = 16k numbers per class, fixed).
Shrink each class covariance toward the shared one: Sigma_c' = (1-a) Sigma_c + a Sigma_shared + eps I (a ~ 0.5).
Score = -1/2 (x-mu_c)^T Sigma_c'^-1 (x-mu_c) - 1/2 log det Sigma_c'. Router = logsumexp over the lesson's classes.
**Source.** FeCAM (Goswami et al., NeurIPS 2023); TAP (arXiv 2611.25478, Nov 2026): shrink-to-shared + log-det is
the single biggest gain (+7.9 points on ImageNet-R). SW-EBP (arXiv 2612.05668, Dec 2026): random GELU projection
to 4500-d + "spiked" class covariances (shared base + a few strong directions per class) + Bayesian predictive
(1+1/n_c) inflation; 83.99% vs joint PEFT 85.55% — currently the strongest exemplar-free number I found.
**Pitfalls.** Full per-class covariance in 4096-d is too big; do QDA in 128-d, or spiked/low-rank in the lifted
space. Combine with Card 1 by adding the log-scores (SW-EBP fuses a generative and a discriminative score).

---

## Card 4 — Experts that know their own territory (entropy / energy / likelihood-ratio selection)   [PRIORITY 3]

**What.** Pick the lesson whose expert is most confident, measured well: (i) lowest entropy (TUNA, ICCV 2025,
arXiv 2508.08165: entropy-based adapter selection, beats RanPAC by +4.5 on ImageNet-A); (ii) energy -logsumexp of
logits; (iii) TPL's in-lesson Mahalanobis in the expert's own hidden layer (needs only that lesson's data, stored
once as mean + shared covariance of the expert's 128 hidden units).
**Expected.** On its own weaker than Card 1 (plain softmax confidence is badly calibrated across separately trained
experts), but as an extra vote in Card 2 it targets exactly the lookalike-group confusions.
**Pitfall.** Each expert's scores need calibration (TPL scales by the mean score on the lesson's own training data).

---

## Card 5 — Gaussian pseudo-feature replay to train any learned router/head   [PRIORITY 3]

**What.** Instead of 20 saved drawings, sample unlimited pseudo-features for old classes from N(mu_c, Sigma_c)
(stored in base space) and train the MLP router on those. HiDe-Prompt (NeurIPS 2023, arXiv 2310.07234) does this
for its task-identity head; FeTrIL / EFC++ / PASS are the same family.
**Why still useful after Card 1.** Lets any NONLINEAR head (MLP, the experts' "not one of mine") be retrained with no
saved data. **Pitfall.** Gaussians miss multimodal doodle classes; mixture of 2-3 components per class, or saved
drawings + Gaussian jitter.

---

## Card 6 — THE OPEN SEAT: grow the representation, keep the closed-form head exact   [breakthrough candidate]

**Where the frontier stops.** Every method above sits on a frozen representation. RanPAC/KLDA/SW-EBP close the gap to
joint training *of the head*; the newest papers (Guided random projection arXiv 2603.19145; SW-EBP; TAP) are all
fighting over the last 1-2 points of that same frozen-feature ceiling. On our setup the base was trained on only 45
categories, so the representation, not the head, is what limits lesson-60 accuracy (big model ~50%). Methods that
grow the representation (adapters per task: EASE, MOS, TUNA, HiDe-PET) lose exactness and need task identification
again — exactly our bottleneck.

**The idea (to build tonight).** Each new lesson trains an expert whose hidden layer h_t(x) (128 units) is a NEW
feature block. Append it to the global feature vector [ReLU-RP(base), h_1, ..., h_t] used by the closed-form head.
Problem: old classes' statistics in the new block are unknown (their data is gone). Fix: because the base is
frozen, every old class's base-feature distribution is fixed forever, so store a generative model of it at the
frozen layer (Gaussian or small mixture, ~16k numbers per class, or the 5-20 saved drawings + Gaussian), push samples
through the new expert, and accumulate the new block's G and S entries (including cross terms with old blocks).
Head stays closed-form and order-invariant up to the sampling error. Representation now grows per lesson at fixed cost.
**Why it could be the breakthrough.** It turns "frozen experts + router" into "continually growing features + exact
global head": a system whose accuracy can exceed the frozen-base ceiling (the thing the big model gets by retraining)
while storing no raw data. I have not found this exact combination; closest relatives are EASE's semantic-guided
prototype complement (approximates old-class prototypes in new adapter subspaces from class similarity, CVPR 2024),
HiDe-Prompt's Gaussian replay, and SEMA's self-expansion.
**Measured (exp/grow.py, lookalike, M=2048 RP + one 128-unit block per expert, lam=30):**
| lesson | RP head only | grow, old-class block stats from real old data (oracle upside) | grow, from base-layer Gaussian | RP head built only from Gaussian samples |
|---|---|---|---|---|
| 10 | 72.3 | 73.9 | 9.7 (collapses) | 68.1 |
| 20 | 65.0 | 67.8 | 2.6 (collapses) | 60.6 |
| 30 | 60.2 | 64.3 | 1.2 (collapses) | 55.9 |
Reading: growing the features helps and the upside rises with lessons (+1.6, +2.8, +4.1 points). The naive way of
filling old classes' new-block statistics from Gaussian samples breaks the head: mixing exact old-block entries with
sampled cross terms gives an inconsistent (not positive semi-definite) Gram matrix. A single 128-d Gaussian per
class also loses ~4 points by itself (last column).
**Consistent fixes to try:** (1) compute old classes' WHOLE contribution (all blocks) from the generator, real data
only for the current lesson — consistent, but needs a better generator than one Gaussian (mixture of 3-5 Gaussians
per class, or a few saved drawings + Gaussian jitter); (2) AnaCP's trick (NeurIPS 2025, arXiv 2511.13880): grow only
LINEAR maps on top of the fixed nonlinear lift, so old-class means/covariances transform exactly, then train the final
classifier on Gaussian pseudo-features (shared covariance, 100 per class); (3) "One Adapter, One Pass" (arXiv
2611.36251, Nov 2026): ONE shared adapter trained continually + analytic classifier + drift compensation of the stored
statistics beats adapter-per-task methods (ImageNet-R 80.4 vs TUNA 78.9, EASE 75.4) at 1/11 the compute; their finding
is that most forgetting is "classifier obsolescence", fixable by correcting the stored statistics.

**Measured, consistent version (exp/grow2.py, lookalike):** old classes kept ONLY as a generator at the frozen base
layer (a k-component Gaussian mixture per class, fit while the lesson's drawings are present; 4 x (128 mean + 128x128
covariance) numbers per class, no drawings), the whole head rebuilt at each checkpoint from real data for the newest
lesson + generator samples for every older class, so the Gram matrix is consistent.
| lesson | exact RP head (M=2048, real stats) | k=1 RP | k=1 grown | k=4 RP | **k=4 grown** |
|---|---|---|---|---|---|
| 10 | 72.3 | 68.4 | 69.5 | 69.9 | 70.9 |
| 30 | 60.2 | 55.6 | 58.4 | 57.3 | **60.8** |
Random groups: lesson 10 k=4 RP 70.5 -> grown 71.5; lesson 30 k=4 RP 54.3 -> grown **57.5** (+3.2); k=1 52.2 -> 54.9.
**LESSON 60 (exp/grow3.py, M=2048, lam=30), zero saved drawings:**
| groups | exact frozen head (real stats) | generator, no growth | **generator + growth** | big retrain-everything |
|---|---|---|---|---|
| lookalike | 48.0 | 45.1 | **50.1** | 50.4 |
| random | 48.0 | 45.1 | **50.0** | 50.3 |
Growth is worth +5 points over the same generator and the gain keeps rising with lessons (+1 at 10, +3.3 at 30, +5 at
60); even with a lossy one-mixture-per-class generator the grown head beats the exact frozen head by +2. Stacking
with a bigger projection (frozen head M=8192 already 53.1% on lookalike) and a better generator is the obvious next
step. Measured follow-ups (lookalike, lesson 60):
- M=4096 + growth, 4-component generator: 47.4 -> **50.5**. A bigger projection absorbs part of the growth gain, so
  the generator's loss becomes the limit.
- M=2048 + growth, **16-component** generator: 46.0 -> **51.4** (vs exact frozen head 48.0, big model 50.4).
  Better generator = more gain. Next: 16-32 components at M=8192 (needs ~6 GB; this container kills jobs above
  ~5 GB, so keep test features in float32 chunks and solve with an in-place Cholesky), or a small normalising flow /
  tiny diffusion model over the 128-d base features as the generator.
Growth adds +3.5 points over the same generator's RP-only head at lesson 30 and the gain rises with lessons, so the
grown, consistent head now passes the exact frozen-feature head (60.8 vs 60.2) and should pull ahead by lesson 60
(running: exp/grow2_lookalike_full.log, grow2_random.log). Better generators (more components, or a tiny flow) close
the 3-point generator loss and add directly to that. THIS is the most promising mechanism I found tonight.

**Cheapest test.** Lessons 1-60 lookalike: global head over [RP(base) | h_1..h_t] with old-class stats from 200 Gaussian
samples per class; compare to Card 1 alone. Watch the cross-term memory: total dim grows 128 per lesson -> cap with a
random projection of the concatenated expert block to a fixed size.

---

## Card 7 — For the future LLM version (not for tonight's doodles)

Latent-LoRA (arXiv 2607.23837, 2026): router with NO trainable parameters — per task a 5-component Gaussian mixture
(means + weights, K-means init) over the FROZEN embedding layer's mean-pooled embeddings, one covariance shared across
tasks; soft-blends LoRA adapters by p(task|x). On T5-Large it beats GainLoRA/InfLoRA/O-LoRA with ~0 forgetting
(SuperNI AP 48.6 vs 46.8 / 39.0 / 27.9). Same family as Card 1/3 and our doodle result: routing from stored statistics
of frozen features beats trained routers. This is the direct path from tonight's doodle system to the language-model
version (route on frozen embeddings with a closed-form statistics head; experts = LoRAs).

Arrow routing (Ostapenko et al., ICML 2024, "Towards Modular LLMs by Building and Reusing a Library of LoRAs",
arXiv 2405.11157): route among LoRA experts with zero data, using each LoRA's top singular vector as its prototype.
Same spirit as Card 1 (router from statistics, not training). Worth remembering when the build moves to a language model.

---

## Sources
- RanPAC https://arxiv.org/abs/2307.02251
- KLDA https://arxiv.org/abs/2412.15571
- TPL https://arxiv.org/abs/2309.15048 (code github.com/linhaowei1/tplr)
- HiDe-Prompt https://arxiv.org/abs/2310.07234 ; HiDe-PET https://arxiv.org/pdf/2407.05229
- TUNA https://arxiv.org/pdf/2508.08165 ; MOS https://arxiv.org/abs/2412.09441
- Guided random projection https://arxiv.org/abs/2603.19145
- SW-EBP https://arxiv.org/html/2612.05668 ; TAP https://arxiv.org/html/2611.25478v1
- Arrow / LoRA library https://arxiv.org/abs/2405.11157
- AnaCP https://arxiv.org/html/2511.13880v1
- One Adapter, One Pass https://arxiv.org/pdf/2611.36251
- EASE https://arxiv.org/abs/2403.12030
- Latent-LoRA https://arxiv.org/html/2607.23837
