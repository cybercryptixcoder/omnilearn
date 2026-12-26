# omnibench: big.py  (split=test, feats=res_mlp.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

This learner keeps no saved drawings; its one result is shown against every saved-drawing budget.

| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 0 | 1 | 3 | **82.0±4.1** | – | – | – | – | – | – | 82.0±4.1 | – |
| lookalike | 0 | 10 | 3 | **60.4±7.6** | – | – | – | – | – | – | 60.4±7.6 | – |
| lookalike | 0 | 30 | 3 | **50.7±3.6** | – | – | – | – | – | – | 50.7±3.6 | – |
| lookalike | 0 | 60 | 3 | **41.8±0.2** | – | – | – | – | – | – | 41.8±0.2 | – |
| lookalike | 5 | 1 | 3 | **82.0±4.1** | – | – | – | – | – | – | 82.0±4.1 | – |
| lookalike | 5 | 10 | 3 | **60.4±7.6** | – | – | – | – | – | – | 60.4±7.6 | – |
| lookalike | 5 | 30 | 3 | **50.7±3.6** | – | – | – | – | – | – | 50.7±3.6 | – |
| lookalike | 5 | 60 | 3 | **41.8±0.2** | – | – | – | – | – | – | 41.8±0.2 | – |
| lookalike | 20 | 1 | 3 | **82.0±4.1** | – | – | – | – | – | – | 82.0±4.1 | – |
| lookalike | 20 | 10 | 3 | **60.4±7.6** | – | – | – | – | – | – | 60.4±7.6 | – |
| lookalike | 20 | 30 | 3 | **50.7±3.6** | – | – | – | – | – | – | 50.7±3.6 | – |
| lookalike | 20 | 60 | 3 | **41.8±0.2** | – | – | – | – | – | – | 41.8±0.2 | – |
| lookalike | 100 | 1 | 3 | **82.0±4.1** | – | – | – | – | – | – | 82.0±4.1 | – |
| lookalike | 100 | 10 | 3 | **60.4±7.6** | – | – | – | – | – | – | 60.4±7.6 | – |
| lookalike | 100 | 30 | 3 | **50.7±3.6** | – | – | – | – | – | – | 50.7±3.6 | – |
| lookalike | 100 | 60 | 3 | **41.8±0.2** | – | – | – | – | – | – | 41.8±0.2 | – |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 387,000 to 387,000
- weights at the end: 439,596 to 439,596
- training rows kept as exact copies (max): 3,000; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [0]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.00 vs 0.00
- FLAGS: ['keeps more training rows than allowed']
