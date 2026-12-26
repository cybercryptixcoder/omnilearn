# FINDINGS.md — landscape stream, for the integrator (Dec 26, 2026, ~10:00 UTC)

Answers the integrator's three questions: (1) what beats RanPAC-style analytic heads and how to adapt the base without
forgetting, (2) few-shot tricks for learning from 5-10 drawings, (3) honest framing of what is new vs known.
Numbers marked **[ours]** were measured on our features (seed 0 only, test split, scripts in `exp/`); everything else is
what the cited paper reports. Experiment cards with more detail: `IDEAS.md`.

---

## 0. Correction first (memory honesty)

My earlier "grow the features" message quoted 51.4% with a **16-component full-covariance Gaussian mixture per class**.
That generator stores ~134k numbers per class, close to the 154k numbers of the class's raw training features
(1200 x 128). It is not a fair compression and must not be claimed as "no saved data". The 4-component version
(~33k numbers per class, ~260 saved rows' worth) is also large next to the analytic head's Gram matrix.
**Equal-memory results** (`exp/grow4.py`, look-alike, lesson 60, M=2048, seed 0; the exact frozen head with no
per-class store scores 48.0%):
| old-class store | numbers per class | head without growth | head with growth |
|---|---|---|---|
| 20 saved rows | 2,560 | 37.9 | 32.8 (growth overfits) |
| diagonal 16-component mixture | 3,855 | 44.1 | **49.2** |
| 1 full Gaussian | 8,385 | 43.2 | 47.4 |
| 128 saved rows | 16,384 | 46.3 | 50.3 |
| 4-comp full mixture | ~33,500 | 45.1 | 50.1 |
| 16-comp full mixture | ~134,000 | 46.0 | 51.4 |
**Verdict: not a fair win.** The best cheap store (diagonal 16-component, ~30 rows' worth) gives +1.2 over the exact
frozen head, but the grown head's own Gram matrix is 9728 x 9728 (~95M numbers), and simply using a bigger random
projection of that size already reaches 53.1% (D=8192, 67M numbers). Per number stored, a bigger fixed head beats
growth. Growth would need compressed expert blocks (e.g. project all experts' hidden units to a fixed 2048) to be
worth revisiting. Side finding: the exact Gram summary (48.0) beats a head rebuilt from 128 saved rows per class
(46.3), so summaries beat replay here.

---

## 1. What beats RanPAC-style analytic heads (2024-2026), and adapting the base without forgetting

Ranked by expected gain for us. All keep a frozen or slowly adapted backbone and a closed-form or statistics-based head.

### 1a. Better head on the same features (cheap, no backbone change)
| Method | What it adds over RanPAC | Reported numbers | Recipe for us |
|---|---|---|---|
| **KLDA / KLDA-E** (AAAI 2025, arXiv 2412.15571) | RBF random Fourier features + LDA with shared covariance; ensemble of 5 draws | Matches joint fine-tuning on 4 text CIL sets (CLINC 95.9 vs joint 95.3); ensemble +~1 pt | **[ours]** RFF lost to ReLU projection by ~10 pts on our 128-d base (bandwidth sigma=8 untuned); 3-draw ReLU ensemble +0.2 pt. Low priority. |
| **AnaCP** (NeurIPS 2025, arXiv 2511.13880) | Closed-form "contrastive projection": ridge to whitened, pushed-apart class prototypes instead of one-hot; 3 heads of D=5000; final classifier trained on Gaussian pseudo-features (100/class, shared covariance) | Claims to reach joint-training accuracy with a strong pre-trained model | Replace one-hot targets in our ridge by separated prototypes (SVD of whitened class means, shrink pairwise cosine). Still exact and order-independent. |
| **SW-EBP** (arXiv 2612.05668, Dec 2026) | Random GELU lift to 4500-d (3 heads) + per-class "spiked" covariances (shared base + 2-10 strong directions per class, random-matrix-theory threshold) + Bayesian (1+1/n_c) inflation, fused with a ridge-like score | 83.99% vs joint PEFT 85.55% (5 datasets, last accuracy); beats AnaCP 83.54 (gap not significant on 12 benchmarks) | Add a per-class low-rank covariance term (top 5 eigen-directions of each class's scatter, ~5x2048 numbers per class) to the shared-covariance score. Expect +1-2 pts. |
| **TAP** (arXiv 2611.25478, Nov 2026) | Per-class Gaussian discriminant with covariance shrunk to the shared one, plus log-det term | Shrink-to-shared is the biggest single gain (+7.9 pts on ImageNet-R vs no shrink) | QDA in the 128-d base space: Sigma_c' = 0.5 Sigma_c + 0.5 Sigma_shared, score includes -1/2 log det. Fuse log-scores with ridge. |
| **Guided random projection SCL-MGSM** (arXiv 2603.19145) | Builds the projection's hidden units from task-1 data with a residual acceptance test instead of pure random | +2-2.5 pts last accuracy over RanPAC on ImageNet-A / OmniBenchmark; +3-7 pts over random init in ablation | Could replace our random 128->2048 map with units chosen on the 45 base categories (legal: base data). |

**[ours] head saturation:** lam from 3 to 100 changes nothing; M=4096 -> 8192 adds +2 pts at lesson 30 (62.8 -> 64.9 look-alike)
and gives 53.1% at lesson 60 (look-alike, 0 saved drawings; big model 50.4%). Note eval's memory accounting: an
8192x8192 Gram matrix is ~67M numbers, MORE than all lesson training features (46M). Fair claim: D<=2048-4096.

### 1b. Adapting the base without forgetting (where the real gain is)
| Method | Mechanism | Reported numbers | Recipe for us |
|---|---|---|---|
| **First-session adaptation** (RanPAC, APER/ADAM, FROST) | Fine-tune the backbone (or a small adapter) on the FIRST session only, then freeze; analytic head after | RanPAC: core part of its 10-62% error reduction; FROST (arXiv 2612.13285) adapter width 64 on base session only | We already do the equivalent: the base is trained on 45 base categories. A stronger base (base stream: v1b 52.2% vs 48.1%) is this lever. |
| **SLCA / SLCA++** (ICCV 2023; arXiv 2408.08295) | Keep training the backbone on every lesson with a 100x smaller learning rate (1e-4 backbone vs 1e-2 head), then re-align the classifier on Gaussian samples from stored per-class mean+covariance (256/class) | Last accuracy 91.5% vs joint 93.2% (CIFAR-100), 77.0 vs 79.6 (ImageNet-R); sequential fine-tuning + slow learner alone 88.9 / 71.8 | Train base (or a top conv block) slowly on each lesson; problem for us: stored class statistics go stale as the base moves -> needs drift compensation (next row). |
| **One Adapter, One Pass** (arXiv 2611.36251, Nov 2026) | ONE shared adapter trained continually + analytic ridge classifier + **drift compensation** of stored statistics + feature distillation | ImageNet-R 80.4 vs TUNA 78.9, EASE 75.4; CIFAR-100 91.0 vs 90.6; 1/11 of TUNA's compute, 7 MB vs 462 MB | Most directly relevant recipe: their finding is that most forgetting in an adapted backbone is "classifier obsolescence" (head statistics computed on old features), fixable by correcting the stored statistics, not by freezing. |
| **Grow the features + generator** **[ours]** | Each expert's hidden layer = new feature block; old classes' statistics in new blocks from a per-class generator at the frozen base layer; head rebuilt consistently | Look-alike lesson 60: +1.2 over the exact frozen head at ~30 rows' worth per class, but the grown Gram matrix is huge | Not a fair win (§0). Don't pursue unless expert blocks are compressed to a fixed size. |

**What to actually try tonight (ranked):** (i) stronger base (already happening); (ii) slow continual training of a
top block + drift compensation via stored per-class mean/covariance of the *input* to that block (our base layer is
frozen below, so those statistics never drift and can be re-pushed through the updated block — the same trick as
our growth experiment, and a clean answer to "classifier obsolescence"); (iii) AnaCP-style separated targets; (iv)
per-class low-rank covariance term (SW-EBP / TAP).

---

## 2. Few-shot: learning a new category from 5-10 user drawings

The app's "teach your own lesson" case. With 5 drawings the class mean is noisy and a covariance is impossible;
the analytic ridge head's new-class weights are also noisy (FROST: cosine 0.43-0.60 to full-data weights from 5
samples, vs 0.88-0.95 for class means).

| Trick | Recipe | Reported gain |
|---|---|---|
| **Prototype + ridge fusion** (FROST, arXiv 2612.13285, Dec 2026) | Keep the analytic head AND a cosine-to-class-mean (prototype) classifier; final logits = 0.5 x ridge + 0.5 x prototype. Balanced Gram: weight each sample by 1/N_c so a 5-shot class counts as much as a 1200-shot class. | CUB-200 86.2% vs TEEN 75.6%; FGVC-Aircraft 43.1 vs 23.9 |
| **TEEN** prototype calibration (NeurIPS 2023, arXiv 2312.05229) | New prototype c_n' = alpha c_n + (1-alpha) sum_b w_b c_b, w = softmax(tau x cos(c_b, c_n)) over existing class means; tau=16, alpha=0.5 (0.1 on CIFAR) | New-class accuracy +10-18 pts over runner-up; overall +0.5-2.4 |
| **Distribution calibration** (ICLR 2021, arXiv 2101.06395) | Tukey transform x^0.5 (needs non-negative features: use the ReLU-lifted ones), borrow mean/covariance of the k=2 nearest existing classes: mu' = (sum neighbours' means + x)/(k+1), Sigma' = mean of neighbours' covariances + 0.21; sample 750 features/class, add to the head | miniImageNet 5-way 1-shot 56.4 -> 68.6 (+12), 5-shot 79.0 -> 82.9 |
| **Augment the few drawings** | Already in the engine (`drawingFeatures(strokes, variations)`): small shifts/rotations/stroke-thickness changes per user drawing before the analytic update | standard; no number for doodles |

**Recipe for the engine:** when a taught class has < 20 drawings, (1) add its drawings + augmentations to the Gram
matrix with per-class weight 1/N_c (balanced), (2) store its mean, (3) at prediction fuse 0.5 x ridge + 0.5 x cosine-
to-mean; optionally TEEN-calibrate the mean toward its nearest existing class means. All closed-form, millisecond cost.

---

## 3. Honest framing: what is known vs what is ours

**Known (do not claim as ours):**
- Closed-form ridge / LDA on random nonlinear features of a frozen backbone, updated from running Gram matrix +
  class sums, exact, order-independent, "cannot forget": RanPAC (NeurIPS 2023), ACIL / GKEAL / DS-AL (2022-2024),
  KLDA (AAAI 2025), FROST (Dec 2026). That it matches joint training of the head is the whole point of those papers.
- Routing to experts from stored statistics instead of a trained router: TPL (ICLR 2024), Latent-LoRA (2026, Gaussian
  mixtures on frozen embeddings), Arrow (ICML 2024). Hierarchical "task id x within-task" decomposition: HiDe-Prompt
  (NeurIPS 2023), Kim et al. (NeurIPS 2022).
- Gaussian pseudo-feature replay from stored class statistics: SLCA (2023), HiDe-Prompt, AnaCP, FeTrIL/EFC++.
- Few-shot calibration: TEEN, distribution calibration.

**Ours / defensible to say:**
- On this specific doodle setup, the known analytic head lifted our earlier system from 39.9% / 33.3% to 48-51%
  (D=2048-4096, 0 saved drawings), matching a model retrained on everything (50.4 / 50.3), at fixed cost per lesson.
  Frame as "we adopted the right known method and verified it beats our own router", not as a discovery.
- The working, in-browser system: teach / quiz / forget a class exactly (subtracting its statistics) live on a page.
  "Exact forgetting by subtraction" follows directly from the method (machine-unlearning literature notes this for
  linear/ridge models), but a live demo of it in a continual-learning playground is a nice, honest product point.
- Growing the representation with a base-layer generator: tested; it does not beat a bigger fixed head at equal
  memory (§0). Don't claim it.

**Wording traps to avoid in the morning report:**
- "Beats the ceiling": the big model is one MLP with a fixed 3000-step budget, not a true upper bound. Say "matches a
  network retrained on all data".
- "No memory": the Gram matrix IS memory. At D=2048 it equals ~110 saved feature rows per category at 300 categories
  (eval's accounting). Say "no saved drawings; a fixed-size summary".
- One seed, test split used for some choices so far: say so, or quote eval's validated numbers.

---

## Sources
RanPAC https://arxiv.org/abs/2307.02251 · KLDA https://arxiv.org/abs/2412.15571 · AnaCP https://arxiv.org/html/2511.13880v1 ·
SW-EBP https://arxiv.org/html/2612.05668 · TAP https://arxiv.org/html/2611.25478v1 · Guided RP https://arxiv.org/abs/2603.19145 ·
SLCA https://arxiv.org/abs/2303.05118 · SLCA++ https://arxiv.org/abs/2408.08295 · One Adapter, One Pass https://arxiv.org/pdf/2611.36251 ·
FROST https://arxiv.org/html/2612.13285 · TEEN https://arxiv.org/abs/2312.05229 · Distribution calibration https://arxiv.org/abs/2101.06395 ·
TPL https://arxiv.org/abs/2309.15048 · HiDe-Prompt https://arxiv.org/abs/2310.07234 · Latent-LoRA https://arxiv.org/html/2607.23837 ·
Arrow https://arxiv.org/abs/2405.11157 · EASE https://arxiv.org/abs/2403.12030
