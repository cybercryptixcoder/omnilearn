# Base v2 (stronger frozen base) — notes, Dec 26 2026 08:35-09:45 UTC

All numbers below were run here (seed 0). CPU only, 2 threads, on a 4-core machine shared with other streams (load ~9),
so everything was ~4x slower than an idle machine.

## What was built
- Data: first 30,000 rows of each of the 45 BASE categories only (split.json "base"), fetched by HTTP range
  request (download_base.py). Stored in /home/user/basev2/raw/ (1.0 GB). No lesson category was downloaded or seen.
  Rows 0-27,999 train, rows 28,000-29,999 held-out test (90,000 drawings).
- Model (model_v2.py, `BaseV2`): conv3x3(1->32)+BN+ReLU at 28x28, conv3x3 stride 2 (32->64) -> 14x14,
  residual blocks 64 (14x14), 128 (7x7), 256 (4x4), global average pool -> 256 numbers. 1,242,080 weights (5.0 MB).
  Input unchanged: 28x28 grayscale in [0,1] (common.to_tensor).
- Training (train_v2.py): AdamW peak 3e-3 (wd 0.05 on weights), batch 256, label smoothing 0.1, random
  rotate +-0.25 rad / scale +-20% / shift +-15%, wall-clock schedule (4% warmup + cosine) over 2100 s.
  Got only 653 steps = 167,168 drawings seen (about 0.13 epoch of the 1.26 M training rows) because of CPU contention
  (80-85 drawings/s). 2361 s total incl. final test.
- Features (feats_v2.py): normalised with mean/std of base-category rows 0-499 (22,500 drawings), then all 1500 rows of
  each of the 300 lesson categories -> /home/user/basev2/task_feats_v2.pt (dict cat -> (1500,256) float32, 440 MB).
  970 s.

## Results
Base test accuracy (45-way, held-out rows 28,000-29,999): **77.5%** (v1: 80.0%, but on a different split —
random 9,000 of rows 0-3,999; v1 trained 6 epochs / ~4,000 steps, v2 only 653 steps). So v2 is NOT a better
45-way classifier yet, but its features transfer better to the 300 unseen categories:

Analytic head (shared/bench.py + analytic_rf.py, D=2048, zero saved drawings), accuracy on all classes so far:

| lesson | lookalike v1 | lookalike v2 | random v1 | random v2 |
|---|---|---|---|---|
| 10 | 72.5 | 75.7 | 72.8 | 75.3 |
| 30 | 60.3 | 64.2 | 57.2 | 60.9 |
| 60 | 48.1 | 52.2 | 48.1 | 52.2 |

MLP "ceiling" (ceiling_v2.py: 1 hidden layer 256, dropout 0.2, Adam 1e-3 wd 1e-4, 3000 steps, batch 256, trained on all
training rows of the first T lessons; lessons identical to shared/bench.py, lookalike grouping always from v1 features):

| T | lookalike v1 | lookalike v2 | random v1 | random v2 |
|---|---|---|---|---|
| 10 | 73.3 | 76.4 | 74.0 | 76.5 |
| 30 | 62.7 | 65.7 | 59.1 | 62.4 |
| 60 | 50.5 | 54.1 | 50.4 | 54.1 |

(v1 ceiling rerun here reproduces the earlier 62.4 / 50.4 within 0.3.)
The analytic head with v2 (52.2) now beats the old rule-breaking v1 ceiling (50.4) at lesson 60.

## Files
- model_v2.py (definition + load_base_v2), base_v2.pt (weights, also /home/user/basev2/base_v2.pt),
  feat_norm_v2.pt, train_result.json, train_v2a.log
- results/analytic_rf_both_task_feats_v2.json, results/ceiling_base_v1.json, results/ceiling_base_v2.json
- /home/user/basev2/task_feats_v2.pt (features), /home/user/basev2/ckpt.pt (last training checkpoint)

## Next step (not run): train longer
v2 saw only 0.13 epoch; more steps should help both the base accuracy and transfer. Commands (resumable; rerun the same
command after an interruption; TAG keeps files separate):
    cd /home/user/basev2 && python3 /mnt/project-files/omnilearn-night/mechanisms/base_v2/train_v2.py 10800 _long
    python3 /mnt/project-files/omnilearn-night/mechanisms/base_v2/feats_v2.py /home/user/basev2/base_v2_long.pt _long
    cd /mnt/project-files/omnilearn-night/shared && OMP_NUM_THREADS=1 python3 bench.py \
        /mnt/project-files/omnilearn-night/mechanisms/base_v2/analytic_rf.py --feats /home/user/basev2/task_feats_v2_long.pt
Note: shared/bench.py sets no thread limit; use OMP_NUM_THREADS to cap it.
