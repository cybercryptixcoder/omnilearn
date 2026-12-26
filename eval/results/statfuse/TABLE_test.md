# omnibench: statfuse.py  (split=test, feats=res_mlp.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

This learner keeps no saved drawings; its one result is shown against every saved-drawing budget.

| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 0 | 1 | 3 | **78.5±5.0** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 10 | 3 | **59.0±9.0** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 30 | 3 | **49.5±4.1** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 60 | 3 | **41.0±0.3** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 1 | 3 | **78.5±5.0** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 10 | 3 | **59.0±9.0** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 30 | 3 | **49.5±4.1** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 60 | 3 | **41.0±0.3** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 1 | 3 | **78.5±5.0** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 10 | 3 | **59.0±9.0** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 30 | 3 | **49.5±4.1** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 60 | 3 | **41.0±0.3** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 1 | 3 | **78.5±5.0** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 10 | 3 | **59.0±9.0** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 30 | 3 | **49.5±4.1** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 60 | 3 | **41.0±0.3** | – | – | – | – | – | – | – | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 674,584 to 674,584
- weights at the end: 1,029,420 to 1,029,420
- training rows kept as exact copies (max): 0; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [0]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.68 vs 0.46
- FLAGS: none
- router picks the right lesson at the end (mean): 47.7%
