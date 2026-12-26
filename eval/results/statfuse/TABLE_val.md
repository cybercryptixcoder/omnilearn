# omnibench: statfuse.py  (split=val, feats=res_mlp.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

This learner keeps no saved drawings; its one result is shown against every saved-drawing budget.

| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 0 | 1 | 1 | **94.0±nan** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 10 | 1 | **80.3±nan** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 30 | 1 | **72.6±nan** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 60 | 1 | **63.8±nan** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 1 | 1 | **94.0±nan** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 10 | 1 | **80.3±nan** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 30 | 1 | **72.6±nan** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 60 | 1 | **63.8±nan** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 1 | 1 | **94.0±nan** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 10 | 1 | **80.3±nan** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 30 | 1 | **72.6±nan** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 60 | 1 | **63.8±nan** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 1 | 1 | **94.0±nan** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 10 | 1 | **80.3±nan** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 30 | 1 | **72.6±nan** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 60 | 1 | **63.8±nan** | – | – | – | – | – | – | – | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 674,584 to 674,584
- weights at the end: 1,029,420 to 1,029,420
- training rows kept as exact copies (max): 0; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [0]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.73 vs 0.48
- FLAGS: none
- router picks the right lesson at the end (mean): 68.6%
