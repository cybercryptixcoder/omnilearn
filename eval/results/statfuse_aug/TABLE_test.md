# omnibench: statfuse_aug.py  (split=test, feats=aug_res_mlp.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

This learner keeps no saved drawings; its one result is shown against every saved-drawing budget.

| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 0 | 1 | 3 | **92.4±1.0** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 10 | 3 | **79.1±4.4** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 30 | 3 | **71.6±3.8** | – | – | – | – | – | – | – | – |
| lookalike | 0 | 60 | 3 | **64.0±0.1** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 1 | 3 | **92.4±1.0** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 10 | 3 | **79.1±4.4** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 30 | 3 | **71.6±3.8** | – | – | – | – | – | – | – | – |
| lookalike | 5 | 60 | 3 | **64.0±0.1** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 1 | 3 | **92.4±1.0** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 10 | 3 | **79.1±4.4** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 30 | 3 | **71.6±3.8** | – | – | – | – | – | – | – | – |
| lookalike | 20 | 60 | 3 | **64.0±0.1** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 1 | 3 | **92.4±1.0** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 10 | 3 | **79.1±4.4** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 30 | 3 | **71.6±3.8** | – | – | – | – | – | – | – | – |
| lookalike | 100 | 60 | 3 | **64.0±0.1** | – | – | – | – | – | – | – | – |
| random | 0 | 1 | 3 | **95.5±2.4** | – | – | – | – | – | – | – | – |
| random | 0 | 10 | 3 | **81.4±5.2** | – | – | – | – | – | – | – | – |
| random | 0 | 30 | 3 | **71.6±4.8** | – | – | – | – | – | – | – | – |
| random | 0 | 60 | 3 | **63.5±0.1** | – | – | – | – | – | – | – | – |
| random | 5 | 1 | 3 | **95.5±2.4** | – | – | – | – | – | – | – | – |
| random | 5 | 10 | 3 | **81.4±5.2** | – | – | – | – | – | – | – | – |
| random | 5 | 30 | 3 | **71.6±4.8** | – | – | – | – | – | – | – | – |
| random | 5 | 60 | 3 | **63.5±0.1** | – | – | – | – | – | – | – | – |
| random | 20 | 1 | 3 | **95.5±2.4** | – | – | – | – | – | – | – | – |
| random | 20 | 10 | 3 | **81.4±5.2** | – | – | – | – | – | – | – | – |
| random | 20 | 30 | 3 | **71.6±4.8** | – | – | – | – | – | – | – | – |
| random | 20 | 60 | 3 | **63.5±0.1** | – | – | – | – | – | – | – | – |
| random | 100 | 1 | 3 | **95.5±2.4** | – | – | – | – | – | – | – | – |
| random | 100 | 10 | 3 | **81.4±5.2** | – | – | – | – | – | – | – | – |
| random | 100 | 30 | 3 | **71.6±4.8** | – | – | – | – | – | – | – | – |
| random | 100 | 60 | 3 | **63.5±0.1** | – | – | – | – | – | – | – | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 674,584 to 674,584
- weights at the end: 1,029,420 to 1,029,420
- training rows kept as exact copies (max): 0; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [0]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.64 vs 0.53
- FLAGS: none
