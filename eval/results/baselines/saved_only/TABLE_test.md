# omnibench: saved_only.py  (split=test, feats=res_mlp.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.



| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 10 | 1 | 3 | **82.3±5.4** | – | – | – | – | 82.3±5.4 | – | – | +0.0±0.0 vs saved_only |
| lookalike | 10 | 10 | 3 | **59.8±7.5** | – | – | – | – | 59.8±7.5 | – | – | +0.0±0.0 vs saved_only |
| lookalike | 10 | 30 | 3 | **49.7±3.2** | – | – | – | – | 49.7±3.2 | – | – | +0.0±0.0 vs saved_only |
| lookalike | 10 | 60 | 3 | **40.4±0.6** | – | – | – | – | 40.4±0.6 | – | – | +0.0±0.0 vs saved_only |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 387,000 to 387,000
- weights at the end: 110,124 to 110,124
- training rows kept as exact copies (max): 3,000; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [384000]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.00 vs 0.00
- FLAGS: none
