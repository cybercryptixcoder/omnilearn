# omnibench: base_rf.py  (split=val, feats=res_mlp_3m.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

This learner keeps no saved drawings; its one result is shown against every saved-drawing budget.

| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 0 | 1 | 1 | **93.0±nan** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 10 | 1 | **80.1±nan** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 30 | 1 | **69.7±nan** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 60 | 1 | **58.6±nan** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 1 | 1 | **93.0±nan** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 10 | 1 | **80.1±nan** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 30 | 1 | **69.7±nan** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 60 | 1 | **58.6±nan** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 1 | 1 | **93.0±nan** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 10 | 1 | **80.1±nan** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 30 | 1 | **69.7±nan** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 60 | 1 | **58.6±nan** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 1 | 1 | **93.0±nan** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 10 | 1 | **80.1±nan** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 30 | 1 | **69.7±nan** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 60 | 1 | **58.6±nan** | – | – | – | – | – | – | – | – |
| random | 0 | 1 | 1 | **95.4±nan** | – | – | – | – | – | – | – | – |
| random | 0 | 10 | 1 | **79.8±nan** | – | – | – | – | – | – | – | – |
| random | 0 | 30 | 1 | **67.0±nan** | – | – | – | – | – | – | – | – |
| random | 0 | 60 | 1 | **58.6±nan** | – | – | – | – | – | – | – | – |
| random | 5 | 1 | 1 | **95.4±nan** | – | – | – | – | – | – | – | – |
| random | 5 | 10 | 1 | **79.8±nan** | – | – | – | – | – | – | – | – |
| random | 5 | 30 | 1 | **67.0±nan** | – | – | – | – | – | – | – | – |
| random | 5 | 60 | 1 | **58.6±nan** | – | – | – | – | – | – | – | – |
| random | 20 | 1 | 1 | **95.4±nan** | – | – | – | – | – | – | – | – |
| random | 20 | 10 | 1 | **79.8±nan** | – | – | – | – | – | – | – | – |
| random | 20 | 30 | 1 | **67.0±nan** | – | – | – | – | – | – | – | – |
| random | 20 | 60 | 1 | **58.6±nan** | – | – | – | – | – | – | – | – |
| random | 100 | 1 | 1 | **95.4±nan** | – | – | – | – | – | – | – | – |
| random | 100 | 10 | 1 | **79.8±nan** | – | – | – | – | – | – | – | – |
| random | 100 | 30 | 1 | **67.0±nan** | – | – | – | – | – | – | – | – |
| random | 100 | 60 | 1 | **58.6±nan** | – | – | – | – | – | – | – | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 5,685,248 to 5,685,248
- weights at the end: 0 to 0
- training rows kept as exact copies (max): 0; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [0]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.97 vs 1.01
- FLAGS: none
