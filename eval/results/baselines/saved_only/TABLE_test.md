# omnibench: saved_only.py  (split=test, feats=res_big_3m.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.



| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 44 | 1 | 3 | **87.8±2.6** | – | – | – | – | 87.8±2.6 | – | – | +0.0±0.0 vs saved_only |
| lookalike | 44 | 10 | 3 | **71.0±6.3** | – | – | – | – | 71.0±6.3 | – | – | +0.0±0.0 vs saved_only |
| lookalike | 44 | 30 | 3 | **62.3±3.8** | – | – | – | – | 62.3±3.8 | – | – | +0.0±0.0 vs saved_only |
| lookalike | 44 | 60 | 3 | **53.4±0.7** | – | – | – | – | 53.4±0.7 | – | – | +0.0±0.0 vs saved_only |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 2,125,200 to 2,125,200
- weights at the end: 118,316 to 118,316
- training rows kept as exact copies (max): 13,200; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [2112000]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.00 vs 0.00
- FLAGS: none
