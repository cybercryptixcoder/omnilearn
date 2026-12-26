# omnibench: stats_router.py  (split=val, feats=feats_multi.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

This learner keeps no saved drawings; its one result is shown against every saved-drawing budget.

| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 0 | 1 | 1 | **86.8±nan** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 10 | 1 | **76.7±nan** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 30 | 1 | **66.8±nan** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 60 | 1 | **55.5±nan** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 1 | 1 | **86.8±nan** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 10 | 1 | **76.7±nan** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 30 | 1 | **66.8±nan** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 60 | 1 | **55.5±nan** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 1 | 1 | **86.8±nan** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 10 | 1 | **76.7±nan** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 30 | 1 | **66.8±nan** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 60 | 1 | **55.5±nan** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 1 | 1 | **86.8±nan** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 10 | 1 | **76.7±nan** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 30 | 1 | **66.8±nan** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 60 | 1 | **55.5±nan** | – | – | – | – | – | – | – | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 45,367,596 to 45,367,596
- weights at the end: 0 to 0
- training rows kept as exact copies (max): 0; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [0]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 20.29 vs 10.29
- FLAGS: none
- router picks the right lesson at the end (mean): 62.6%
