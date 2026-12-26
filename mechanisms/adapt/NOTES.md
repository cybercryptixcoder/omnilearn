# adapt/ : can the representation keep improving under the rules? (lookalike lessons, seed 0, k = 20)

All numbers below were run here (CPU, 1-2 threads). Accuracy = test drawings of every category taught so far.
Files: `ceiling.py`, `adapt.py`, `aug_head.py`, `rawdata.py`, `summarize.py`; results `results_*.json`
(`results_summary.json` collects them), logs in `logs/`.

## 1. True ceiling (breaks the rules on purpose): whole base v1 + linear head fine-tuned end-to-end on ALL training
drawings, augmentation as in train_base.py, AdamW + one-cycle, 2 epochs, batch 256
| categories | end-to-end ceiling | frozen-feature MLP ceiling | frozen closed-form head (D=2048) |
|---|---|---|---|
| 150 (lesson 30) | **63.9** (59.1 after epoch 1) | 62.4 | 60.1 |
| 300 (lesson 60) | **55.5** (49.8 after epoch 1) | 50.4 | 47.9 |
Headroom from learning the representation is small at 150 categories (+1.5 over the frozen MLP) and grows with
the number of categories (+5.1 at 300). Still rising between epochs, so more epochs would give a bit more.

## 2. Mechanism: "adapting base + statistics transport" (adapt.py)
After each lesson the top conv layer (c4; c1-c3 frozen) and a persistent softmax head take 60 steps
(batch 128 lesson drawings + 64 saved drawings) with feature distillation to the previous network (beta = 1).
The predictor is the closed-form ridge head on random features (D = 2048, lambda 100, same recipe as
analytic.py) of the ADAPTING base. Its sums G (2048x2048) and Q (2048 x classes) are carried into the new
feature space after each update by a linear map: G <- A^T G A, Q <- A^T Q, with A the ridge map (prior A = I,
lambda 1000) from old to new random features, fitted on drawings seen under both networks. Then the new lesson
is added exactly in the new space.
Stored: G 4.2M numbers + Q 2048 per class + c4 weights 147k + head 129 per class + 20 saved drawings per category
(their c3 activations are cached, which is the same as keeping the raw drawings). Per lesson ~30 s on 1 thread
(train ~7 s, transport ~13 s: two 2048^3 products), flat in the number of lessons.

| lesson | frozen closed-form head | transport, A fitted on lesson only | **transport, A fitted on lesson + saved** | oracle (exact sums in adapted space, diagnostic) | softmax head of the same net |
|---|---|---|---|---|---|
| 1 | 91.6 | 91.6 | 91.6 | | 88.0 |
| 5 | 74.6 | 76.1 | 76.3 | | 64.5 |
| 10 | 71.9 | 73.2 | 73.4 | | 59.5 |
| 15 | 67.7 | 68.6 | 69.3 | 69.6 (A both) | 52.6 |
| 20 | 64.5 | 65.3 | **66.2** | | 51.4 |
| 30 | 60.1 | 59.6 | **61.4** | 61.9 (A lesson) / 61.9 (A both) | 46.3 |

What worked / didn't
- The adapted representation really is better: with exact sums it gives 61.9 vs 60.1 at lesson 30 even though
  c4 moved very little (relative change of the features ~1e-4 per lesson).
- Unbiased "control-variate" transport (add (n_c/k) x sum over saved drawings of [phi_new phi_new^T - (A^T phi_old)(A^T phi_old)^T])
  is a disaster: 9% at lesson 5, 30% at lesson 2, although G and Q were within 0.3% / 0.7% of the exact sums.
  The ridge head reads G's small-eigenvalue directions, and 20 saved drawings scaled by 60 put noise exactly there.
  Lesson: transport must be low-noise, not unbiased. Plain A^T G A (no correction) is what works.
- A fitted on the lesson's drawings only lets errors pile up: +1.5 at lesson 5, +0.35 at 25, -0.4 at 30
  (transport error 2.3 points by lesson 30 vs the oracle). Fitting A on lesson + saved drawings (covers old
  categories' directions) cuts the error to 0.3 points at lesson 15 (69.3 vs oracle 69.6) and 0.6 at lesson 30
  (61.4 vs 61.9): the gain over the frozen head then holds at +1.3 to +1.7 at every checkpoint (76.3/73.4/69.3/66.2/64.0/61.4
  vs 74.6/71.9/67.7/64.5/62.5/60.1 at lessons 5/10/15/20/25/30).
- Training-time augmentation of the closed-form head (aug_head.py, 4 augmented copies per drawing, frozen base):
  no gain (74.3 vs 74.6 at lesson 5); test-time augmentation +0.3. Stopped after lesson 5.
- More plastic net (c3+c4, beta 0.3, 120 steps, A on lesson only): 76.1 / 71.9 at lessons 5 / 10, i.e. no better
  than c4 at lesson 10 because transport error grows with plasticity. Stopped at lesson ~13 to free the thread.

## 3. Plain pixel-level replay baseline (whole network + growing softmax head, 60 steps per lesson,
batch 128 lesson + 64 saved drawings, no distillation), ~35-45 s per lesson:
softmax head 88.3 / 62.6 / 59.9 / 52.1 / 46.6 at lessons 1/5/10/20/30 (vs frozen closed-form 91.6/74.6/71.9/64.5/60.1).
The same run's transported closed-form head collapses (54.3 / 40.2 / 31.3 / 25.9) because the whole network drifts
(features change ~1% per lesson, 100x more than with c4 + distillation; G off by 12%, Q by 20% at lesson 30).
But with exact sums its features score 61.7 at lesson 30 (oracle): even plain replay improves the representation;
what fails is carrying the old statistics along. The softmax head of every continually trained network stays far
below the closed-form head (46-47 vs 60 at lesson 30).

## Next step
- Transport error is the bottleneck, not representation gain: the oracle shows 61.7-61.9 at lesson 30 for every
  adapted net, the end-to-end ceiling is 63.9 (150 categories) / 55.5 (300). Fitting A on lesson + saved drawings
  brought the error from 2.3 to 0.6 points. Next: with that fit, raise plasticity (c3+c4, beta 0.1-0.3) and run 60
  lessons, where the headroom is largest (+7.6 over the frozen closed-form head at 300 categories).
- Cheaper/safer variants to try: transport every few lessons (fewer hops, "sleep"), larger lambda only for the
  transported part, or a direct one-hop map from frozen base v1 (always computable on saved drawings) for old
  categories so errors cannot accumulate.
- Biggest lever overall is still the base itself: the tiny 4-conv, 128-number base is the ceiling (55.5 even with
  full end-to-end training on all 300 categories).

## How to rerun / extend
- Best mechanism: `python3 adapt.py --T 30 --upper c4 --beta 1 --steps 60 --Gcorr 0 --Qcorr 0 --Afit both --oracle 30 --tag X`
  (`--T 60` for all lessons, ~30 min on 1 thread; `--oracle ""` skips the slow diagnostic). Runs are not
  checkpointed mid-run; restart from scratch. `ceiling.py` resumes per epoch from ckpt_ceiling_T{T}.pt.
- Note: for ~20 minutes three threads ran instead of two (a queued run started early by mistake); no numbers affected.
- `results_adapt_c4_b1_s60.json` is the failed control-variate run; `results_adapt_debug.json` the 2-lesson debug runs.
