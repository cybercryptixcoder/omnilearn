# omnibench: statfuse.py  (split=test, feats=res_big_3m.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

This learner keeps no saved drawings; its one result is shown against every saved-drawing budget.

| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 0 | 1 | 3 | **92.6±0.1** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 10 | 3 | **79.8±5.2** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 30 | 3 | **72.6±4.1** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 60 | 3 | **65.3±0.2** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 1 | 3 | **92.6±0.1** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 10 | 3 | **79.8±5.2** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 30 | 3 | **72.6±4.1** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 60 | 3 | **65.3±0.2** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 1 | 3 | **92.6±0.1** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 10 | 3 | **79.8±5.2** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 30 | 3 | **72.6±4.1** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 60 | 3 | **65.3±0.2** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 1 | 3 | **92.6±0.1** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 10 | 3 | **79.8±5.2** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 30 | 3 | **72.6±4.1** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 60 | 3 | **65.3±0.2** | – | – | – | – | – | – | – | – |
| random | 0 | 1 | 3 | **95.7±2.4** | – | – | – | – | – | – | – | – |
| random | 0 | 10 | 3 | **82.2±5.1** | – | – | – | – | – | – | – | – |
| random | 0 | 30 | 3 | **72.7±4.5** | – | – | – | – | – | – | – | – |
| random | 0 | 60 | 3 | **64.7±0.1** | – | – | – | – | – | – | – | – |
| random | 5 | 1 | 3 | **95.7±2.4** | – | – | – | – | – | – | – | – |
| random | 5 | 10 | 3 | **82.2±5.1** | – | – | – | – | – | – | – | – |
| random | 5 | 30 | 3 | **72.7±4.5** | – | – | – | – | – | – | – | – |
| random | 5 | 60 | 3 | **64.7±0.1** | – | – | – | – | – | – | – | – |
| random | 20 | 1 | 3 | **95.7±2.4** | – | – | – | – | – | – | – | – |
| random | 20 | 10 | 3 | **82.2±5.1** | – | – | – | – | – | – | – | – |
| random | 20 | 30 | 3 | **72.7±4.5** | – | – | – | – | – | – | – | – |
| random | 20 | 60 | 3 | **64.7±0.1** | – | – | – | – | – | – | – | – |
| random | 100 | 1 | 3 | **95.7±2.4** | – | – | – | – | – | – | – | – |
| random | 100 | 10 | 3 | **82.2±5.1** | – | – | – | – | – | – | – | – |
| random | 100 | 30 | 3 | **72.7±4.5** | – | – | – | – | – | – | – | – |
| random | 100 | 60 | 3 | **64.7±0.1** | – | – | – | – | – | – | – | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 847,000 to 847,000
- weights at the end: 1,275,180 to 1,275,180
- training rows kept as exact copies (max): 0; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [0]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.71 vs 0.50
- FLAGS: none
- router picks the right lesson at the end (mean): 67.4%
