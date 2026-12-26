# omnibench: base_rf.py  (split=val, feats=res_big_3m.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

This learner keeps no saved drawings; its one result is shown against every saved-drawing budget.

| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 0 | 1 | 1 | **94.0±nan** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 10 | 1 | **80.5±nan** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 30 | 1 | **70.3±nan** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 60 | 1 | **59.1±nan** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 1 | 1 | **94.0±nan** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 10 | 1 | **80.5±nan** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 30 | 1 | **70.3±nan** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 60 | 1 | **59.1±nan** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 1 | 1 | **94.0±nan** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 10 | 1 | **80.5±nan** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 30 | 1 | **70.3±nan** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 60 | 1 | **59.1±nan** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 1 | 1 | **94.0±nan** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 10 | 1 | **80.5±nan** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 30 | 1 | **70.3±nan** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 60 | 1 | **59.1±nan** | – | – | – | – | – | – | – | – |
| random | 0 | 1 | 1 | **96.0±nan** | – | – | – | – | – | – | – | – |
| random | 0 | 10 | 1 | **80.3±nan** | – | – | – | – | – | – | – | – |
| random | 0 | 30 | 1 | **67.4±nan** | – | – | – | – | – | – | – | – |
| random | 0 | 60 | 1 | **59.1±nan** | – | – | – | – | – | – | – | – |
| random | 5 | 1 | 1 | **96.0±nan** | – | – | – | – | – | – | – | – |
| random | 5 | 10 | 1 | **80.3±nan** | – | – | – | – | – | – | – | – |
| random | 5 | 30 | 1 | **67.4±nan** | – | – | – | – | – | – | – | – |
| random | 5 | 60 | 1 | **59.1±nan** | – | – | – | – | – | – | – | – |
| random | 20 | 1 | 1 | **96.0±nan** | – | – | – | – | – | – | – | – |
| random | 20 | 10 | 1 | **80.3±nan** | – | – | – | – | – | – | – | – |
| random | 20 | 30 | 1 | **67.4±nan** | – | – | – | – | – | – | – | – |
| random | 20 | 60 | 1 | **59.1±nan** | – | – | – | – | – | – | – | – |
| random | 100 | 1 | 1 | **96.0±nan** | – | – | – | – | – | – | – | – |
| random | 100 | 10 | 1 | **80.3±nan** | – | – | – | – | – | – | – | – |
| random | 100 | 30 | 1 | **67.4±nan** | – | – | – | – | – | – | – | – |
| random | 100 | 60 | 1 | **59.1±nan** | – | – | – | – | – | – | – | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 5,750,784 to 5,750,784
- weights at the end: 0 to 0
- training rows kept as exact copies (max): 0; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [0]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.99 vs 1.02
- FLAGS: none
