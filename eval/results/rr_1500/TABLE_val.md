# omnibench: rr_1500.py  (split=val, feats=base_v1)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

| groups | saved/cat | lesson | seeds | this learner | plain | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 5 | 1 | 1 | **89.2±nan** | – | – | – | – | – | – |
| lookalike | 5 | 10 | 1 | **58.8±nan** | – | – | – | – | – | – |
| lookalike | 5 | 30 | 1 | **44.5±nan** | – | – | – | – | – | – |
| lookalike | 20 | 1 | 1 | **88.4±nan** | – | – | – | – | – | – |
| lookalike | 20 | 10 | 1 | **63.7±nan** | – | – | – | – | – | – |
| lookalike | 20 | 30 | 1 | **51.1±nan** | – | – | – | – | – | – |
| lookalike | 100 | 1 | 1 | **88.6±nan** | – | – | – | – | – | – |
| lookalike | 100 | 10 | 1 | **68.0±nan** | – | – | – | – | – | – |
| lookalike | 100 | 30 | 1 | **57.6±nan** | – | – | – | – | – | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 96,750 to 1,935,000
- weights at the end: 559,314 to 559,314
- training rows kept as exact copies (max): 15,000; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [96000, 384000, 1920000]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 1.00 vs 0.76
- FLAGS: none
- router picks the right lesson at the end (mean): 57.0%
