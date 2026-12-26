# feat/: what the frozen base features can do with closed-form learners

All numbers: seed 0, cached frozen base v1 features, 60 lessons x 5 categories, accuracy on the test rows
(1200-1499) of every category taught so far. Every hyper-parameter (ridge lambda, LDA shrink, QDA alpha,
temperatures, blend weights) was picked on validation rows 1100-1199 with the model fit to rows 0-1099; the
reported model then uses all 1200 training rows. Test rows were never used to choose anything.
Zero saved drawings in every method here. 1 CPU thread. Raw JSON in results/, logs in logs/,
headline table in results/summary.json (python3 collect.py).

Numbers to beat (from CONTEXT.md / RESULTS.md, k=20): MLP retrained on all data so far ("ceiling", breaks the
rules) look/random: lesson 10 73.3/74.3, lesson 30 62.4/59.1, lesson 60 50.4/50.3. Closed-form head D=2048: 47.9.

Note: at lesson 60 every category is taught in both groupings, and every order-free method below (closed-form
heads, QDA) sees exactly the same training rows, so its lesson-60 accuracy is the same for both groupings
(checked for QDA: 50.66 in both runs). Only lessons 10/30 and anything with experts depend on the grouping.

## 1. Bigger / different random features (closed-form head = running G, S)

Feature map phi(x) = [x, 1, f(x R + b)], R fixed random. Memory: G is D x D (D(D+1)/2 numbers) + D per category.

Screen at D=2048, lookalike, lesson 60 (test acc; val acc picks lambda / shrink):

| features | ridge | LDA in feature space |
|---|---|---|
| ReLU, bias spread 0.5 (old head) | 47.83 | 49.07 |
| ReLU, bias 0 (arc-cosine kernel) | 48.00 | **49.33** (best on val, 49.99) |
| ReLU, bias spread 1.5 | 46.32 | 47.26 |
| RFF (Gaussian kernel), bandwidth scale 0.5 / 1 / 2 | 48.28 / 48.19 / 47.14 | 49.18 / 49.04 / 48.24 |

ReLU "scale" alone does nothing (ReLU is scale-free; 0.5 and 2 give identical results). The feature family moves
things by about 1 point; D moves them by 2-3 points:

ReLU bias 0, D=4096 (G = 8.4M numbers):

| | lesson 10 | lesson 30 | lesson 60 |
|---|---|---|---|
| lookalike ridge | **73.97** (lesson right 85.3, within 82.5) | **62.91** (71.1 / 81.9) | 50.77 (57.7 / 79.1) |
| lookalike LDA | 73.53 | 62.55 | **51.28** (lesson right 58.3, within lesson 77.6) |
| random ridge | **74.79** (77.4 / 90.6) | **59.41** (60.7 / 89.2) | same rows as lookalike, not run separately |
| random LDA | 74.02 | 59.40 | same as lookalike, not run separately |

So at D=4096 the closed-form head is above the retrain-everything MLP at all three checkpoints, both groupings,
while keeping no drawings. D=8192 was not run here: the lead's D=8192 run was killed by the machine running out
of memory (16 GB shared by all helpers), and a second copy would have risked other helpers' runs.

## 2. Gaussians in base space instead of G

Kept per category: mean + covariance in the 128-number base space (128 + 8,256 = 8,384 numbers; 2.5M for 300
categories; compare G at D=2048 = 2.1M and D=4096 = 8.4M symmetric numbers) and a pooled covariance (8,256).

(a) Rebuilding the random-feature head by sampling 1200 pseudo-drawings per category through phi (D=2048, ReLU b0.5,
exact head = 49.07 LDA / 47.83 ridge at 60, 60.2 at 30):

| Gaussians kept | lesson 30 (LDA / ridge) | lesson 60 (LDA / ridge) |
|---|---|---|
| shared covariance (38k + 8k numbers) | 48.87 / 48.37 | 38.28 / 36.46 |
| covariance per category (2.5M) | 56.12 / 55.90 | 44.94 / 43.76 |
| diagonal per category (77k) | 47.06 / 47.41 | 36.80 / 35.66 |

Sampling loses 4-5 points vs the exact head even with full per-category covariances.

(b) Using the same Gaussians directly as the classifier (QDA: log-likelihood under each category's Gaussian, its
covariance shrunk toward the pooled one by alpha picked on validation) is much better, and needs no random features:

| | lesson 10 | lesson 30 | lesson 60 |
|---|---|---|---|
| LDA in base space (shared cov) | – | 51.32 | 40.39 |
| QDA, lookalike (alpha 0.6) | 70.84 | 60.88 | 50.66 (LR 57.7, within 80.9) |
| QDA, random (alpha 0.6) | 70.70 | 57.54 | 50.66 (LR 51.5, within 91.7) |
| QDA on x^0.75 of the raw base outputs, lookalike (alpha 0.6/0.6/0.45) | 72.17 | 62.98 | 52.66 (LR 59.6, within 81.9) |
| **QDA on x^0.5, lookalike (alpha 0.45)** | not run | **63.72** | **53.73** (LR 60.6, within 82.4) |

The power transform (raw base outputs are post-ReLU averages, so non-negative and skewed; x -> x^p, standardised
with lesson 1's own statistics) is worth +2 to +3 points. Validation accuracy at lesson 60 picks the power:
p=1 51.14, p=0.75 53.36, p=0.5 54.19, p=0.35 53.52 (p=0.35 test: 63.19 at 30, 53.22 at 60), so p=0.5 is the pick. QDA^0.5 beats the MLP ceiling at 30 and 60
(63.72 vs 62.4, 53.73 vs 50.4) with 2.5M numbers kept, no random features, no saved drawings, and its statistics live
in base space (so they can be moved if the base changes). Because it is order-free, its lesson-60 number holds for
the random grouping too (random-grouping runs done for p=1 only: 70.70 / 57.54 / 50.66).
Cost per lesson: 5 means + 5 covariances (128x128); prediction cost grows with categories (one 128x128 triangular
solve per category per drawing, about 2 min for 90k test drawings x 300 categories on 1 thread).

## 3. Hybrid: closed-form / QDA picks the lesson, frozen experts pick inside it

Experts: MLP 128->128->5, 300 Adam steps, batch 256, one per lesson, frozen (as long_run.py). Within their lesson
they are right 82.5% (lookalike, lesson 60) vs 77-78% for the closed-form head and 81% for QDA.

Lookalike, D=2048 ReLU b0 LDA head, QDA alpha 0.6 (no power transform):

| | lesson 10 | lesson 30 | lesson 60 |
|---|---|---|---|
| RF head alone | 71.79 | 60.48 | 49.33 |
| RF head lesson posterior x experts | 72.52 | 61.70 | 50.60 |
| QDA alone | 70.84 | 60.88 | 50.66 |
| QDA lesson posterior x experts | 72.23 | 62.05 | **51.60** |
| QDA + RF head (no experts) | 71.50 | 61.80 | 51.34 |

Experts add about +1 to +1.3 points on top of either head on lookalike.

Best combination, lookalike lesson 60 (D=4096 ReLU b0 LDA head, QDA on x^0.75 alpha 0.45, experts as above):

| | accuracy | lesson right | within lesson |
|---|---|---|---|
| RF head D=4096 alone | 51.28 | 58.33 | 77.60 |
| RF head x experts | 52.00 | 57.97 | 82.45 |
| QDA^0.75 alone | 52.66 | 59.62 | 81.85 |
| QDA^0.75 lesson posterior x experts | 53.58 | 59.66 | 83.17 |
| QDA^0.75 + RF head (no experts) | 53.49 | 60.31 | 82.25 |
| **all three: (QDA^0.75 + RF head) picks lesson, experts pick inside** | **54.07** | 60.28 | 83.03 |

(Ceiling 50.4. Picked on validation: RF temperature, blend weight w=2, lesson temperature 3, expert weight beta=2,
blend 0.3. Some picks sat on the edge of their grid, so a wider grid might add a little.) QDA^0.5 was found after
this run; it alone (53.73) is already near the all-three number, so all three with QDA^0.5 should be higher, not run.

Random grouping, D=2048 RF head, QDA without power transform (the weaker settings; only 10/30 run for time):

| | lesson 10 | lesson 30 |
|---|---|---|
| RF head alone | 72.21 | 57.37 |
| RF head x experts | 72.53 | 57.56 |
| QDA alone | 70.70 | 57.54 |
| QDA x experts | 71.25 | 57.93 |
| QDA + RF head | 71.51 | 58.29 |
| all three | 71.69 | 58.46 |

On random groups experts help little (+0.2 to +0.5): they are already 91.6% right inside their lesson and the
heads are 87-91% there too; picking the lesson (59%) is the whole problem.

Memory of the all-three system: G at D=4096 (8.4M symmetric numbers) + S (4096 x 300 = 1.2M) + Gaussians (2.5M) +
60 experts (128*128+128+128*5+5 = 17,157 each = 1.03M). About 13M numbers, no drawings.

## 4. Proof 3 (four very different skills, 10 categories each), closed-form head, zero saved drawings

Base v1 features of the skills images (as src/skills.py). Validation = last 10% of each class's training rows.
Average of the four per-skill accuracies after all four lessons (the way RESULTS.md reports it), plus overall:

| method | digits | clothing | doodles | spoken | mean of 4 | overall | skill right |
|---|---|---|---|---|---|---|---|
| closed-form ridge D=2048 | 96.5 | 81.3 | 91.0 | 66.0 | 83.70 | 88.84 | 98.57 |
| closed-form LDA D=2048 | 96.4 | 80.9 | 91.1 | 69.0 | 84.38 | 88.84 | 98.74 |
| closed-form ridge D=4096 | 97.2 | 82.4 | 91.7 | 74.3 | 86.42 | 89.92 | 98.77 |
| **closed-form LDA D=4096** | 97.1 | 82.3 | 92.3 | 75.0 | **86.66** | 90.04 | 98.95 |
| QDA in base space (alpha 0.3) | 96.1 | 76.4 | 89.9 | 77.3 | 84.93 | 87.14 | 98.37 |

RESULTS.md, k=20: experts + router 80.8, big model retrained on everything 86.1. The D=4096 closed-form head matches
the big model (86.66 vs 86.1) with no saved examples.

## Takeaways for the build

1. The rule-abiding learner can beat "retrain an MLP on everything" on the same frozen features. Simplest winner:
   per-category Gaussians on x^0.5 of the base outputs (QDA, alpha ~0.45): 53.7 vs 50.4 at lesson 60, 63.7 vs 62.4
   at lesson 30. No training loop at all; adding a category = computing its mean and covariance.
2. Closed-form random-feature heads need D >= 4096 to pass the ceiling (51.3 at 60); D is the main lever, the
   feature family is not.
3. Rebuilding a random-feature head from sampled Gaussians loses 4-5 points; use the Gaussians directly instead.
4. Frozen experts still add ~1 point (lookalike) as the "within lesson" stage; all three together reach 54.1.
5. The remaining bottleneck is "which lesson" (lesson right ~60% at lesson 60 lookalike, ~59% random at 30).

