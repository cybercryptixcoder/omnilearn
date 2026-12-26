# omnibench: ref_experts.py  (split=test, feats=base_v1)

Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.



| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lookalike | 20 | 1 | 3 | **89.3±2.2** | 89.8±2.8 | 81.0±4.3 | 88.2±2.3 | 89.8±2.8 | 80.3±6.0 | 89.3±2.2 | 89.8±1.9 | -0.5±0.8 vs plain |
| lookalike | 20 | 10 | 3 | **63.0±8.7** | 8.2±3.7 | 55.0±9.0 | 62.0±7.5 | 53.9±9.4 | 55.5±9.3 | 63.0±8.7 | 73.2±5.6 | +0.0±0.0 vs ref_experts |
| lookalike | 20 | 30 | 3 | **50.7±5.2** | 2.9±0.6 | 44.4±5.5 | 50.2±5.1 | 40.7±7.2 | 46.0±4.9 | 50.7±5.2 | 64.5±4.4 | +0.0±0.0 vs ref_experts |
| lookalike | 20 | 60 | 3 | **40.3±0.7** | 1.3±0.3 | 35.3±0.0 | 40.4±0.0 | 32.1±2.1 | 36.9±0.8 | 40.3±0.7 | 55.8±0.5 | -0.0±0.7 vs slda |
| lookalike | 44 | 1 | 3 | **89.4±2.2** | 89.8±2.8 | 81.0±4.3 | 88.2±2.3 | – | 83.0±2.5 | 89.4±2.2 | 89.8±1.9 | -0.4±0.9 vs plain |
| lookalike | 44 | 10 | 3 | **65.4±7.4** | 8.2±3.7 | 55.0±9.0 | 62.0±7.5 | – | 61.2±9.3 | 65.4±7.4 | 73.2±5.6 | +0.0±0.0 vs ref_experts |
| lookalike | 44 | 30 | 3 | **53.5±4.8** | 2.9±0.6 | 44.4±5.5 | 50.2±5.1 | – | 51.2±5.6 | 53.5±4.8 | 64.5±4.4 | +0.0±0.0 vs ref_experts |
| lookalike | 44 | 60 | 3 | **43.4±0.5** | 1.3±0.3 | 35.3±0.0 | 40.4±0.0 | – | 42.5±0.2 | 43.4±0.5 | 55.8±0.5 | +0.0±0.0 vs ref_experts |
| lookalike | 148 | 1 | 3 | **89.5±2.3** | 89.8±2.8 | 81.0±4.3 | 88.2±2.3 | – | 86.6±2.4 | 89.5±2.3 | 89.8±1.9 | -0.3±0.6 vs plain |
| lookalike | 148 | 10 | 3 | **68.0±6.8** | 8.2±3.7 | 55.0±9.0 | 62.0±7.5 | – | 66.8±7.7 | 68.0±6.8 | 73.2±5.6 | +0.0±0.0 vs ref_experts |
| lookalike | 148 | 30 | 3 | **57.3±5.0** | 2.9±0.6 | 44.4±5.5 | 50.2±5.1 | – | 57.5±4.5 | 57.3±5.0 | 64.5±4.4 | -0.2±0.6 vs saved_only |
| lookalike | 148 | 60 | 3 | **47.2±0.2** | 1.3±0.3 | 35.3±0.0 | 40.4±0.0 | – | 48.4±0.4 | 47.2±0.2 | 55.8±0.5 | -1.2±0.5 vs saved_only |
| random | 20 | 1 | 3 | **92.6±3.2** | 93.0±3.0 | 86.0±5.6 | 92.0±0.7 | 93.0±3.0 | 87.3±0.9 | 92.6±3.2 | 92.7±2.5 | -0.3±0.6 vs plain |
| random | 20 | 10 | 3 | **59.5±8.5** | 9.1±0.3 | 58.9±7.2 | 65.0±8.1 | 52.1±8.0 | 59.3±6.6 | 59.5±8.5 | 76.4±6.3 | -5.5±1.6 vs slda |
| random | 20 | 30 | 3 | **43.9±4.5** | 3.1±0.1 | 44.1±3.5 | 49.6±4.3 | 37.8±4.1 | 45.7±4.2 | 43.9±4.5 | 64.9±4.1 | -5.6±1.7 vs slda |
| random | 20 | 60 | 3 | **34.1±0.4** | 1.5±0.1 | 35.3±0.0 | 40.4±0.0 | 29.7±2.3 | 36.9±0.7 | 34.1±0.4 | 55.8±0.4 | -6.3±0.4 vs slda |
| random | 148 | 1 | 3 | **92.6±2.6** | 93.0±3.0 | 86.0±5.6 | 92.0±0.7 | – | 90.5±1.4 | 92.6±2.6 | 92.7±2.5 | -0.4±1.3 vs plain |
| random | 148 | 10 | 3 | **69.1±8.7** | 9.1±0.3 | 58.9±7.2 | 65.0±8.1 | – | 70.3±7.3 | 69.1±8.7 | 76.4±6.3 | -1.2±1.4 vs saved_only |
| random | 148 | 30 | 3 | **55.1±3.5** | 3.1±0.1 | 44.1±3.5 | 49.6±4.3 | – | 57.5±4.6 | 55.1±3.5 | 64.9±4.1 | -2.4±1.2 vs saved_only |
| random | 148 | 60 | 3 | **44.6±0.4** | 1.5±0.1 | 35.3±0.0 | 40.4±0.0 | – | 48.4±0.2 | 44.6±0.4 | 55.8±0.4 | -3.8±0.4 vs saved_only |

## Audit (measured by the harness)

- stored numbers at the end (not weights): 774,000 to 5,727,600
- weights at the end: 1,085,604 to 1,085,604
- training rows kept as exact copies (max): 44,400; allowed k x classes
- replay budget it is compared at (k x classes x dim floats): [768000, 1689600, 5683200]
- test-batch agreement (min): 1.0000
- seconds per lesson, first 5 vs last 5 (mean): 0.73 vs 0.68
- FLAGS: none
- router picks the right lesson at the end (mean): 42.9%
