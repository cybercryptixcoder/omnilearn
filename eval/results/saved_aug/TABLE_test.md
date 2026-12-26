# omnibench: saved_aug.py  (split=test, feats=aug_v1_mlp_2m.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.



| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 29 | 1 | 3 | **85.9±3.1** | – | – | – | – | – | – | – | – |
| lookalike | 29 | 10 | 3 | **65.9±8.3** | – | – | – | – | – | – | – | – |
| lookalike | 29 | 30 | 3 | **57.3±4.8** | – | – | – | – | – | – | – | – |
| lookalike | 29 | 60 | 3 | **48.3±0.4** | – | – | – | – | – | – | – | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 5,576,700 to 5,576,700
- weights at the end: 110,124 to 110,124
- training rows kept as exact copies (max): 8,700; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [5568000]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.00 vs 0.01
- FLAGS: none
