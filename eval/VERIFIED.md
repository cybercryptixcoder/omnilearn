# VERIFIED: claimed wins, rerun independently with omnibench

Kept by the eval stream. Every number here was rerun by this stream with `eval/omnibench.py` (fixed lessons,
harness-chosen saved drawings, paired seeds, measured memory). A claim not listed here has not been checked yet.
Status: CONFIRMED (number reproduces within its interval, no leak found), PARTLY (reproduces with a caveat that
changes how it should be described), REJECTED (does not reproduce, or depends on a leak).

## Baselines (test split, 60 lessons, mean of 5 seeds with 95% interval)

(filling in: see results/baselines/*/TABLE_test.md)

## Claims

(none checked yet)

## Leak and fairness notes

- Validation split: rows 1100-1199 of each category. Anything tuned (steps, lambda, width, shrinkage, thresholds)
  must be picked on `--split val`. Picking on test rows, even on lesson 1 only, counts as tuning on test.
- Memory: a fixed-size summary (a D x D matrix) is allowed, but it is counted and reported next to saved-drawing
  replay holding the same amount of numbers. At 300 categories and 128 numbers per drawing: k=20 replay is
  768k numbers, k=100 is 3.84M, a D=2048 Gram matrix is 4.2M, D=4096 is 16.8M, D=6144 is 37.7M (all 360k lesson
  training rows are 46M numbers).
