# omnibench: ps_1000.py  (split=val, feats=base_v1)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

| groups | saved/cat | lesson | seeds | this learner | plain | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 5 | 1 | 1 | **91.8±nan** | – | – | – | – | – | – |
| lookalike | 5 | 10 | 1 | **40.0±nan** | – | – | – | – | – | – |
| lookalike | 5 | 30 | 1 | **28.6±nan** | – | – | – | – | – | – |
| lookalike | 20 | 1 | 1 | **91.8±nan** | – | – | – | – | – | – |
| lookalike | 20 | 10 | 1 | **55.2±nan** | – | – | – | – | – | – |
| lookalike | 20 | 30 | 1 | **42.6±nan** | – | – | – | – | – | – |
| lookalike | 100 | 1 | 1 | **91.8±nan** | – | – | – | – | – | – |
| lookalike | 100 | 10 | 1 | **64.4±nan** | – | – | – | – | – | – |
| lookalike | 100 | 30 | 1 | **54.0±nan** | – | – | – | – | – | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 96,750 to 1,935,000
- weights at the end: 71,574 to 71,574
- training rows kept as exact copies (max): 15,000; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [96000, 384000, 1920000]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 11.76 vs 6.58
- FLAGS: none
