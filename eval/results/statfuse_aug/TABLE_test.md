# omnibench: statfuse_aug.py  (split=test, feats=aug_v1_mlp_2m.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

This learner keeps no saved drawings; its one result is shown against every saved-drawing budget.

| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 0 | 1 | 3 | **91.7±0.4** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 10 | 3 | **77.4±5.4** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 30 | 3 | **69.3±4.7** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 60 | 3 | **61.3±0.0** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 1 | 3 | **91.7±0.4** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 10 | 3 | **77.4±5.4** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 30 | 3 | **69.3±4.7** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 60 | 3 | **61.3±0.0** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 1 | 3 | **91.7±0.4** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 10 | 3 | **77.4±5.4** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 30 | 3 | **69.3±4.7** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 60 | 3 | **61.3±0.0** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 1 | 3 | **91.7±0.4** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 10 | 3 | **77.4±5.4** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 30 | 3 | **69.3±4.7** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 60 | 3 | **61.3±0.0** | – | – | – | – | – | – | – | – |
| random | 0 | 1 | 3 | **94.6±2.0** | – | – | – | – | – | – | – | – |
| random | 0 | 10 | 3 | **79.9±5.7** | – | – | – | – | – | – | – | – |
| random | 0 | 30 | 3 | **69.2±4.5** | – | – | – | – | – | – | – | – |
| random | 0 | 60 | 3 | **60.8±0.1** | – | – | – | – | – | – | – | – |
| random | 5 | 1 | 3 | **94.6±2.0** | – | – | – | – | – | – | – | – |
| random | 5 | 10 | 3 | **79.9±5.7** | – | – | – | – | – | – | – | – |
| random | 5 | 30 | 3 | **69.2±4.5** | – | – | – | – | – | – | – | – |
| random | 5 | 60 | 3 | **60.8±0.1** | – | – | – | – | – | – | – | – |
| random | 20 | 1 | 3 | **94.6±2.0** | – | – | – | – | – | – | – | – |
| random | 20 | 10 | 3 | **79.9±5.7** | – | – | – | – | – | – | – | – |
| random | 20 | 30 | 3 | **69.2±4.5** | – | – | – | – | – | – | – | – |
| random | 20 | 60 | 3 | **60.8±0.1** | – | – | – | – | – | – | – | – |
| random | 100 | 1 | 3 | **94.6±2.0** | – | – | – | – | – | – | – | – |
| random | 100 | 10 | 3 | **79.9±5.7** | – | – | – | – | – | – | – | – |
| random | 100 | 30 | 3 | **69.2±4.5** | – | – | – | – | – | – | – | – |
| random | 100 | 60 | 3 | **60.8±0.1** | – | – | – | – | – | – | – | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 674,584 to 674,584
- weights at the end: 1,029,420 to 1,029,420
- training rows kept as exact copies (max): 0; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [0]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.88 vs 0.73
- FLAGS: none
