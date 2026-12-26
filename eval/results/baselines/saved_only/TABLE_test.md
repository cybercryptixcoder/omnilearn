# omnibench: saved_only.py  (split=test, feats=res_mlp.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.



| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 44 | 1 | 3 | **86.9±3.6** | – | – | – | – | 86.9±3.6 | – | – | +0.0±0.0 vs saved_only |
| lookalike | 44 | 10 | 3 | **69.5±7.6** | – | – | – | – | 69.5±7.6 | – | – | +0.0±0.0 vs saved_only |
| lookalike | 44 | 30 | 3 | **60.2±4.1** | – | – | – | – | 60.2±4.1 | – | – | +0.0±0.0 vs saved_only |
| lookalike | 44 | 60 | 3 | **51.6±0.2** | – | – | – | – | 51.6±0.2 | – | – | +0.0±0.0 vs saved_only |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 1,702,800 to 1,702,800
- weights at the end: 110,124 to 110,124
- training rows kept as exact copies (max): 13,200; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [1689600]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.00 vs 0.00
- FLAGS: none
