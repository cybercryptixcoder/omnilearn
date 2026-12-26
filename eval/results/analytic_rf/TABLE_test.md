# omnibench: analytic_rf.py  (split=test, feats=v1_mlp_2m.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

This learner keeps no saved drawings; its one result is shown against every saved-drawing budget.

| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 0 | 1 | 3 | **90.1±0.5** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 10 | 3 | **75.8±6.4** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 30 | 3 | **64.6±5.2** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 60 | 3 | **53.8±0.0** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 1 | 3 | **90.1±0.5** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 10 | 3 | **75.8±6.4** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 30 | 3 | **64.6±5.2** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 60 | 3 | **53.8±0.0** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 1 | 3 | **90.1±0.5** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 10 | 3 | **75.8±6.4** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 30 | 3 | **64.6±5.2** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 60 | 3 | **53.8±0.0** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 1 | 3 | **90.1±0.5** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 10 | 3 | **75.8±6.4** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 30 | 3 | **64.6±5.2** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 60 | 3 | **53.8±0.0** | – | – | – | – | – | – | – | – |
| random | 0 | 1 | 3 | **94.2±2.5** | – | – | – | – | – | – | – | – |
| random | 0 | 10 | 3 | **78.5±6.5** | – | – | – | – | – | – | – | – |
| random | 0 | 30 | 3 | **64.7±4.7** | – | – | – | – | – | – | – | – |
| random | 0 | 60 | 3 | **53.8±0.0** | – | – | – | – | – | – | – | – |
| random | 5 | 1 | 3 | **94.2±2.5** | – | – | – | – | – | – | – | – |
| random | 5 | 10 | 3 | **78.5±6.5** | – | – | – | – | – | – | – | – |
| random | 5 | 30 | 3 | **64.7±4.7** | – | – | – | – | – | – | – | – |
| random | 5 | 60 | 3 | **53.8±0.0** | – | – | – | – | – | – | – | – |
| random | 20 | 1 | 3 | **94.2±2.5** | – | – | – | – | – | – | – | – |
| random | 20 | 10 | 3 | **78.5±6.5** | – | – | – | – | – | – | – | – |
| random | 20 | 30 | 3 | **64.7±4.7** | – | – | – | – | – | – | – | – |
| random | 20 | 60 | 3 | **53.8±0.0** | – | – | – | – | – | – | – | – |
| random | 100 | 1 | 3 | **94.2±2.5** | – | – | – | – | – | – | – | – |
| random | 100 | 10 | 3 | **78.5±6.5** | – | – | – | – | – | – | – | – |
| random | 100 | 30 | 3 | **64.7±4.7** | – | – | – | – | – | – | – | – |
| random | 100 | 60 | 3 | **53.8±0.0** | – | – | – | – | – | – | – | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 5,685,248 to 5,685,248
- weights at the end: 0 to 0
- training rows kept as exact copies (max): 0; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [0]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 1.19 vs 1.22
- FLAGS: none
