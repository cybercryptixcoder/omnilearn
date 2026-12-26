# How the baselines were tuned (validation split only)

All sweeps: look-alike lessons, seed 0, 30 lessons, `--split val` (learn on rows 0-1099, score on rows 1100-1199).
Test rows were never looked at. Accuracy after lesson 30 (150 categories).

| Baseline | Setting tried | k=5 | k=20 | k=100 | Picked |
|---|---|---|---|---|---|
| saved only (retrained from scratch) | 400 steps | 34.8 | 47.8 | 53.3 | rule: about 25 passes over the saved rows, 400 to 4000 steps |
| | 1500 steps | 34.8 | 47.1 | 56.6 | (= 400 steps at k=5 and 20, ~1500 at k=100 after 30 lessons) |
| | 4000 steps | 35.0 | 47.1 | 56.8 | |
| | 10000 steps | – | – | 55.5 | |
| plain + saved (half of each batch saved) | 300 steps per lesson | 28.7 | 42.7 | 53.8 | 300 (more steps did not help) |
| | 1000 steps per lesson | – | 42.6 | 54.0 | |
| experts + router (repo), router steps | 400 | 45.3 | 52.6 | 55.2 | same 25-pass rule as saved only |
| | 1500 | 44.5 | 51.1 | 57.6 | |
| shared-covariance LDA (no saved drawings), shrinkage | 0.01 / 0.1 / 0.3 | 51.6 / 51.3 / 50.7 | | | 0.01 |
| class means only (no saved drawings) | – | 45.7 | | | |

Big model (ceiling, keeps everything), k irrelevant:

| Steps / hidden units | 3000 / 256 (repo's) | 6000 / 512 | 12000 / 1024 | 24000 / 1024 | 12000 / 2048 |
|---|---|---|---|---|---|
| Accuracy after lesson 30 | 62.5 | 64.7 | **66.5** | 66.0 | 66.4 |

Picked: 1024 hidden units, about 15 passes over all data (2000 to 24000 steps). The repo's ceiling was
under-trained by about 4 points, so old claims of "close to the ceiling" were measured against a low ceiling.
