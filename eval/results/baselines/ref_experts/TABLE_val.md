# omnibench: ref_experts.py  (split=val, feats=base_v1)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.

| groups | saved/cat | lesson | seeds | this learner | plain | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 20 | 1 | 1 | **88.4±nan** | – | – | – | 88.4±nan | – | +0.0±nan vs ref_experts |
| lookalike | 20 | 10 | 1 | **64.5±nan** | – | – | – | 64.5±nan | – | +0.0±nan vs ref_experts |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 129,000 to 129,000
- weights at the end: 208,454 to 208,454
- training rows kept as exact copies (max): 1,000; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [128000]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 1.58 vs 1.33
- FLAGS: none
- router picks the right lesson at the end (mean): 74.3%
