# omnibench: big.py  (split=test, feats=res_big_3m.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

This learner keeps no saved drawings; its one result is shown against every saved-drawing budget.

| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 0 | 1 | 1 | **92.9±nan** | – | – | – | – | – | – | 92.9±nan | – |
| lookalike | 0 | 10 | 1 | **81.1±nan** | – | – | – | – | – | – | 81.1±nan | – |
| lookalike | 0 | 30 | 1 | **74.3±nan** | – | – | – | – | – | – | 74.3±nan | – |
| lookalike | 0 | 60 | 1 | **65.8±nan** | – | – | – | – | – | – | 65.8±nan | – |
| lookalike | 5 | 1 | 1 | **92.9±nan** | – | – | – | – | – | – | 92.9±nan | – |
| lookalike | 5 | 10 | 1 | **81.1±nan** | – | – | – | – | – | – | 81.1±nan | – |
| lookalike | 5 | 30 | 1 | **74.3±nan** | – | – | – | – | – | – | 74.3±nan | – |
| lookalike | 5 | 60 | 1 | **65.8±nan** | – | – | – | – | – | – | 65.8±nan | – |
| lookalike | 20 | 1 | 1 | **92.9±nan** | – | – | – | – | – | – | 92.9±nan | – |
| lookalike | 20 | 10 | 1 | **81.1±nan** | – | – | – | – | – | – | 81.1±nan | – |
| lookalike | 20 | 30 | 1 | **74.3±nan** | – | – | – | – | – | – | 74.3±nan | – |
| lookalike | 20 | 60 | 1 | **65.8±nan** | – | – | – | – | – | – | 65.8±nan | – |
| lookalike | 100 | 1 | 1 | **92.9±nan** | – | – | – | – | – | – | 92.9±nan | – |
| lookalike | 100 | 10 | 1 | **81.1±nan** | – | – | – | – | – | – | 81.1±nan | – |
| lookalike | 100 | 30 | 1 | **74.3±nan** | – | – | – | – | – | – | 74.3±nan | – |
| lookalike | 100 | 60 | 1 | **65.8±nan** | – | – | – | – | – | – | 65.8±nan | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 57,960,000 to 57,960,000
- weights at the end: 472,364 to 472,364
- training rows kept as exact copies (max): 360,000; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [0]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.00 vs 0.00
- FLAGS: ['keeps more training rows than allowed']
