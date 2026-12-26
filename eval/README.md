# omnibench: shared scoring and honesty checks (eval stream)

One command scores any learner the same way every other stream is scored, on the same lessons, seeds and saved
drawings, against every baseline on the same seeds, and audits it for leaks.

```bash
cd /mnt/project-files/omnilearn-night/eval
python3 omnibench.py path/to/my_learner.py --split val --quick   # tune here: validation rows, k=20, both groupings, seeds 0-2, 30 lessons
python3 omnibench.py path/to/my_learner.py --quick               # same grid on test rows (for a claim)
python3 omnibench.py path/to/my_learner.py --full                # k 0/5/20/100, both groupings, seeds 0-4, 60 lessons
python3 omnibench.py path/to/my_learner.py --k 5 --groups random --seeds 0 1 2 --lessons 60
python3 omnibench.py path/to/my_learner.py --table               # re-print the table from saved runs
```

Results land in `results/<learner name>/` (one JSON per run, cached) and `results/<learner name>/TABLE_<split>.md`.
Needs `torch` and `numpy` (CPU). 4 runs in parallel by default (`--workers`).

## Learner interface

Same as `shared/bench.py`, so those learners run unchanged. A `.py` file with `make(n_classes_total, dim, **kw)`:

| Method | What it gets / returns |
|---|---|
| `make(n, dim, k=, seed=)` | `k` and `seed` passed only if accepted |
| `learn(X, Y, lesson[, saved])` | `X` (rows, dim) features of this lesson's 5 categories, `Y` global class ids, `lesson` 0-based. `saved`: positions in `X` the learner may keep (k per category, chosen by the harness, the same for every method). All other rows must be gone after `learn` returns; fixed-size summaries are fine but are counted. |
| `predict(X)` | class ids `(n,)` or scores `(n, seen)`. Runs on a deep copy of the learner. |
| `route(X)` | optional, lesson ids; reported as router accuracy |
| `prepare()` | optional, called before scoring; may only use what the learner holds (used by the big ceiling) |
| `memory_report()` | optional self-report; the harness measures memory itself anyway |

## Protocol (fixed)

- 300 Quick, Draw! lesson categories, none of them among the 45 the base network was trained on.
- Rows per category: **0-1099 train, 1100-1199 validation, 1200-1499 test.** `--split val` learns on 0-1099 and
  scores on 1100-1199; `--split test` learns on 0-1199 and scores on 1200-1499. **Tune only on val.**
- 60 lessons of 5 categories, grouped `lookalike` (categories whose drawings look alike share a lesson) or `random`.
  Lesson order fixed per seed in `splits/lessons.json` (seed 0 = the repo's `long_run.py` lessons).
- Saved drawings per category k in 0, 5, 20, 100, nested, fixed per (seed, category).
- Score: accuracy on held-out drawings of every category taught so far, after lessons 1, 10, 30, 60.
- Other features: `--feats file.pt` (`{category: (1500, dim) tensor}`, normalised). The base that made them must be
  trained only on the 45 base categories (`/mnt/project-files/cl-poc/data/split.json`, key `base`). Baselines must
  then be rerun on the same features (`--baselines --feats file.pt`).

## Baselines (`baselines/`)

| Name | What it is |
|---|---|
| plain | one network trained on each new lesson only |
| plain_saved | the same, with half of every batch from the saved drawings |
| saved_only | a network retrained from scratch on the saved drawings after every lesson |
| ref_experts | the repo's current system: frozen expert per lesson with "not one of mine", router retrained on saved drawings |
| big | breaks the rules on purpose: keeps everything, retrains from scratch before scoring (ceiling) |

Baseline step counts were tuned on the validation split (see `BASELINE_TUNING.md`), so a win cannot come from an
under-trained baseline.

## Audit (measured, not self-reported)

| Check | Flag when |
|---|---|
| exact copies of training rows in the learner's state | more than k x categories so far |
| predictions on 8 shuffled chunks vs the whole test set | agreement below 99.5% (test-time pooling) |
| seconds per lesson, first 5 vs last 5 | more than 3x growth |
| stored numbers (not weights) | always reported, with the equal-memory replay budget (k x categories x dim) |

`audit_tests/` holds three cheating learners; the harness flags all three.

## Verification

`VERIFIED.md` lists every claimed win that was rerun here, with the confirmed numbers, and any claim that was
rejected and why.
