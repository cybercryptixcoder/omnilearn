# omnibench: big_12000_2048.py  (split=val, feats=base_v1)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

| groups | saved/cat | lesson | seeds | this learner | plain | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 0 | 1 | 1 | **90.8±nan** | – | – | – | – | – | – |
| lookalike | 0 | 10 | 1 | **74.0±nan** | – | – | – | – | – | – |
| lookalike | 0 | 30 | 1 | **66.4±nan** | – | – | – | – | – | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 21,285,000 to 21,285,000
- weights at the end: 571,542 to 571,542
- training rows kept as exact copies (max): 165,000; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [0]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.00 vs 0.00
- FLAGS: ['keeps more training rows than allowed']
