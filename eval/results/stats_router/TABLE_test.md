# omnibench: stats_router.py  (split=test, feats=feats_multi.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

This learner keeps no saved drawings; its one result is shown against every saved-drawing budget.

| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 0 | 1 | 3 | **82.7±2.3** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 10 | 3 | **76.1±5.6** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 30 | 3 | **65.7±4.7** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 60 | 3 | **55.3±0.0** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 1 | 3 | **82.7±2.3** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 10 | 3 | **76.1±5.6** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 30 | 3 | **65.7±4.7** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 60 | 3 | **55.3±0.0** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 1 | 3 | **82.7±2.3** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 10 | 3 | **76.1±5.6** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 30 | 3 | **65.7±4.7** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 60 | 3 | **55.3±0.0** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 1 | 3 | **82.7±2.3** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 10 | 3 | **76.1±5.6** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 30 | 3 | **65.7±4.7** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 60 | 3 | **55.3±0.0** | – | – | – | – | – | – | – | – |
| random | 0 | 1 | 3 | **85.4±3.5** | – | – | – | – | – | – | – | – |
| random | 0 | 10 | 3 | **78.9±5.8** | – | – | – | – | – | – | – | – |
| random | 0 | 30 | 3 | **65.9±4.4** | – | – | – | – | – | – | – | – |
| random | 0 | 60 | 3 | **55.3±0.0** | – | – | – | – | – | – | – | – |
| random | 5 | 1 | 3 | **85.4±3.5** | – | – | – | – | – | – | – | – |
| random | 5 | 10 | 3 | **78.9±5.8** | – | – | – | – | – | – | – | – |
| random | 5 | 30 | 3 | **65.9±4.4** | – | – | – | – | – | – | – | – |
| random | 5 | 60 | 3 | **55.3±0.0** | – | – | – | – | – | – | – | – |
| random | 20 | 1 | 3 | **85.4±3.5** | – | – | – | – | – | – | – | – |
| random | 20 | 10 | 3 | **78.9±5.8** | – | – | – | – | – | – | – | – |
| random | 20 | 30 | 3 | **65.9±4.4** | – | – | – | – | – | – | – | – |
| random | 20 | 60 | 3 | **55.3±0.0** | – | – | – | – | – | – | – | – |
| random | 100 | 1 | 3 | **85.4±3.5** | – | – | – | – | – | – | – | – |
| random | 100 | 10 | 3 | **78.9±5.8** | – | – | – | – | – | – | – | – |
| random | 100 | 30 | 3 | **65.9±4.4** | – | – | – | – | – | – | – | – |
| random | 100 | 60 | 3 | **55.3±0.0** | – | – | – | – | – | – | – | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 45,367,596 to 45,367,596
- weights at the end: 0 to 0
- training rows kept as exact copies (max): 0; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [0]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 15.87 vs 15.02
- FLAGS: none
- router picks the right lesson at the end (mean): 59.0%
