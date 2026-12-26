# omnibench: slda_0.01.py  (split=val, feats=base_v1)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

| groups | saved/cat | lesson | seeds | this learner | plain | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 0 | 1 | 1 | **88.8±nan** | – | – | – | – | – | – |
| lookalike | 0 | 10 | 1 | **63.3±nan** | – | – | – | – | – | – |
| lookalike | 0 | 30 | 1 | **51.6±nan** | – | – | – | – | – | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 55,084 to 55,084
- weights at the end: 0 to 0
- training rows kept as exact copies (max): 2; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [0]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.01 vs 0.01
- FLAGS: ['keeps more training rows than allowed']
