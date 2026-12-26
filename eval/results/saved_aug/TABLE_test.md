# omnibench: saved_aug.py  (split=test, feats=aug_res_mlp.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.



| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 29 | 1 | 3 | **86.4±3.2** | – | – | – | – | – | – | – | – |
| lookalike | 29 | 10 | 3 | **68.3±6.5** | – | – | – | – | – | – | – | – |
| lookalike | 29 | 30 | 3 | **59.4±3.6** | – | – | – | – | – | – | – | – |
| lookalike | 29 | 60 | 3 | **50.6±1.0** | – | – | – | – | – | – | – | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 5,576,700 to 5,576,700
- weights at the end: 110,124 to 110,124
- training rows kept as exact copies (max): 8,700; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [5568000]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.00 vs 0.00
- FLAGS: none
