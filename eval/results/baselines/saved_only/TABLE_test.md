# omnibench: saved_only.py  (split=test, feats=v1_mlp_2m.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.



| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 44 | 1 | 3 | **86.3±3.4** | – | – | – | – | 86.3±3.4 | – | – | +0.0±0.0 vs saved_only |
| lookalike | 44 | 10 | 3 | **66.3±9.0** | – | – | – | – | 66.3±9.0 | – | – | +0.0±0.0 vs saved_only |
| lookalike | 44 | 30 | 3 | **57.2±5.4** | – | – | – | – | 57.2±5.4 | – | – | +0.0±0.0 vs saved_only |
| lookalike | 44 | 60 | 3 | **48.1±0.3** | – | – | – | – | 48.1±0.3 | – | – | +0.0±0.0 vs saved_only |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 1,702,800 to 1,702,800
- weights at the end: 110,124 to 110,124
- training rows kept as exact copies (max): 13,200; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [1689600]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.00 vs 0.00
- FLAGS: none
