# omnibench: slda.py  (split=test, feats=base_v1)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

This learner keeps no saved drawings; its one result is shown against every saved-drawing budget.

| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 0 | 1 | 4 | **88.0±1.3** | – | 79.9±4.1 | 88.0±1.3 | – | – | – | 89.8±1.0 | +0.0±0.0 vs slda |
| lookalike | 0 | 10 | 4 | **62.5±4.3** | – | 55.6±5.0 | 62.5±4.3 | – | – | – | 73.9±3.6 | +0.0±0.0 vs slda |
| lookalike | 0 | 30 | 4 | **50.3±2.7** | – | 44.6±3.0 | 50.3±2.7 | – | – | – | 64.9±2.6 | +0.0±0.0 vs slda |
| lookalike | 0 | 60 | 4 | **40.4±0.0** | – | 35.3±0.0 | 40.4±0.0 | – | – | – | 55.8±0.2 | +0.0±0.0 vs slda |
| lookalike | 5 | 1 | 4 | **88.0±1.3** | – | 79.9±4.1 | 88.0±1.3 | – | – | – | 89.8±1.0 | +0.0±0.0 vs slda |
| lookalike | 5 | 10 | 4 | **62.5±4.3** | – | 55.6±5.0 | 62.5±4.3 | – | – | – | 73.9±3.6 | +0.0±0.0 vs slda |
| lookalike | 5 | 30 | 4 | **50.3±2.7** | – | 44.6±3.0 | 50.3±2.7 | – | – | – | 64.9±2.6 | +0.0±0.0 vs slda |
| lookalike | 5 | 60 | 4 | **40.4±0.0** | – | 35.3±0.0 | 40.4±0.0 | – | – | – | 55.8±0.2 | +0.0±0.0 vs slda |
| lookalike | 20 | 1 | 4 | **88.0±1.3** | – | 79.9±4.1 | 88.0±1.3 | – | – | – | 89.8±1.0 | +0.0±0.0 vs slda |
| lookalike | 20 | 10 | 4 | **62.5±4.3** | – | 55.6±5.0 | 62.5±4.3 | – | – | – | 73.9±3.6 | +0.0±0.0 vs slda |
| lookalike | 20 | 30 | 4 | **50.3±2.7** | – | 44.6±3.0 | 50.3±2.7 | – | – | – | 64.9±2.6 | +0.0±0.0 vs slda |
| lookalike | 20 | 60 | 4 | **40.4±0.0** | – | 35.3±0.0 | 40.4±0.0 | – | – | – | 55.8±0.2 | +0.0±0.0 vs slda |
| lookalike | 100 | 1 | 4 | **88.0±1.3** | – | 79.9±4.1 | 88.0±1.3 | 89.7±1.5 | – | – | 89.8±1.0 | -1.7±1.5 vs plain_saved |
| lookalike | 100 | 10 | 4 | **62.5±4.3** | – | 55.6±5.0 | 62.5±4.3 | 64.7±4.7 | – | – | 73.9±3.6 | -2.2±0.6 vs plain_saved |
| lookalike | 100 | 30 | 4 | **50.3±2.7** | – | 44.6±3.0 | 50.3±2.7 | 52.2±3.8 | – | – | 64.9±2.6 | -1.9±1.8 vs plain_saved |
| lookalike | 100 | 60 | 4 | **40.4±0.0** | – | 35.3±0.0 | 40.4±0.0 | 42.8±0.8 | – | – | 55.8±0.2 | -2.4±0.8 vs plain_saved |
| random | 0 | 1 | 4 | **92.2±0.7** | – | 86.0±2.9 | 92.2±0.7 | – | – | – | – | +0.0±0.0 vs slda |
| random | 0 | 10 | 4 | **64.8±4.3** | – | 58.4±4.0 | 64.8±4.3 | – | – | – | – | +0.0±0.0 vs slda |
| random | 0 | 30 | 4 | **49.1±2.7** | – | 43.6±2.4 | 49.1±2.7 | – | – | – | – | +0.0±0.0 vs slda |
| random | 0 | 60 | 4 | **40.4±0.0** | – | 35.3±0.0 | 40.4±0.0 | – | – | – | – | +0.0±0.0 vs slda |
| random | 5 | 1 | 4 | **92.2±0.7** | – | 86.0±2.9 | 92.2±0.7 | – | – | – | – | +0.0±0.0 vs slda |
| random | 5 | 10 | 4 | **64.8±4.3** | – | 58.4±4.0 | 64.8±4.3 | – | – | – | – | +0.0±0.0 vs slda |
| random | 5 | 30 | 4 | **49.1±2.7** | – | 43.6±2.4 | 49.1±2.7 | – | – | – | – | +0.0±0.0 vs slda |
| random | 5 | 60 | 4 | **40.4±0.0** | – | 35.3±0.0 | 40.4±0.0 | – | – | – | – | +0.0±0.0 vs slda |
| random | 20 | 1 | 4 | **92.2±0.7** | – | 86.0±2.9 | 92.2±0.7 | – | – | – | – | +0.0±0.0 vs slda |
| random | 20 | 10 | 4 | **64.8±4.3** | – | 58.4±4.0 | 64.8±4.3 | – | – | – | – | +0.0±0.0 vs slda |
| random | 20 | 30 | 4 | **49.1±2.7** | – | 43.6±2.4 | 49.1±2.7 | – | – | – | – | +0.0±0.0 vs slda |
| random | 20 | 60 | 4 | **40.4±0.0** | – | 35.3±0.0 | 40.4±0.0 | – | – | – | – | +0.0±0.0 vs slda |
| random | 100 | 1 | 4 | **92.2±0.7** | – | 86.0±2.9 | 92.2±0.7 | – | – | – | – | +0.0±0.0 vs slda |
| random | 100 | 10 | 4 | **64.8±4.3** | – | 58.4±4.0 | 64.8±4.3 | – | – | – | – | +0.0±0.0 vs slda |
| random | 100 | 30 | 4 | **49.1±2.7** | – | 43.6±2.4 | 49.1±2.7 | – | – | – | – | +0.0±0.0 vs slda |
| random | 100 | 60 | 4 | **40.4±0.0** | – | 35.3±0.0 | 40.4±0.0 | – | – | – | – | +0.0±0.0 vs slda |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 93,784 to 93,784
- weights at the end: 0 to 0
- training rows kept as exact copies (max): 6; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [0]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.01 vs 0.01
- FLAGS: ['keeps more training rows than allowed']
