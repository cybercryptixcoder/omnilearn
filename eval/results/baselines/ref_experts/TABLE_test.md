# omnibench: ref_experts.py  (split=test, feats=v1_mlp_2m.pt)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.



| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 44 | 1 | 1 | **90.8±nan** | – | – | – | – | 87.6±nan | 90.8±nan | 91.3±nan | +0.0±nan vs ref_experts |
| lookalike | 44 | 10 | 1 | **71.7±nan** | – | – | – | – | 68.2±nan | 71.7±nan | 78.4±nan | +0.0±nan vs ref_experts |
| lookalike | 44 | 30 | 1 | **60.1±nan** | – | – | – | – | 58.9±nan | 60.1±nan | 70.8±nan | +0.0±nan vs ref_experts |
| lookalike | 44 | 60 | 1 | **48.8±nan** | – | – | – | – | 48.1±nan | 48.8±nan | 61.6±nan | +0.0±nan vs ref_experts |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 1,702,800 to 1,702,800
- weights at the end: 1,085,604 to 1,085,604
- training rows kept as exact copies (max): 13,200; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [1689600]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.67 vs 0.49
- FLAGS: none
- router picks the right lesson at the end (mean): 51.8%
