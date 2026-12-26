# omnibench: cheat_hidden.py  (split=val, feats=base_v1)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.



| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 20 | 1 | 1 | **80.6±nan** | – | – | – | – | – | 88.4±nan | – | -7.8±nan vs ref_experts |
| lookalike | 20 | 10 | 1 | **55.4±nan** | – | – | – | – | – | 64.5±nan | – | -9.1±nan vs ref_experts |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 387,000 to 387,000
- weights at the end: 0 to 0
- training rows kept as exact copies (max): 3,000; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [128000]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.00 vs 0.00
- FLAGS: ['keeps more training rows than allowed']
