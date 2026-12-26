Saved drawings per category: 20 (methods that keep none ignore this). Split: test. Mean of seeds, 95% interval.

| Method | look-alike @30 | look-alike @60 | random @30 | random @60 | seeds | numbers held at the end (as saved drawings per category) |
|---|---|---|---|---|---|---|
| Plain network (forgets) | 2.9 ± 0.2 | 1.3 ± 0.2 | 3.1 ± 0.1 | 1.5 ± 0.0 | 5 | 0.11M (≈3) |
| Class means only | 44.2 ± 2.3 | 35.3 ± 0.0 | 43.5 ± 1.6 | 35.3 ± 0.0 | 5 | 0.04M (≈1) |
| Shared-covariance LDA | 50.3 ± 2.7 | 40.4 ± 0.0 | 49.1 ± 2.7 | 40.4 ± 0.0 | 4 | 0.09M (≈2) |
| Plain network practising on saved drawings | 40.9 ± 3.2 | 32.2 ± 0.8 | 37.0 ± 2.3 | 29.7 ± 0.9 | 5 | 0.88M (≈23) |
| Network trained on saved drawings only | 45.9 ± 1.8 | 36.9 ± 0.3 | 44.9 ± 2.0 | 36.9 ± 0.3 | 5 | 0.88M (≈23) |
| Experts + router (repo, Dec 26 PoC) | 50.5 ± 2.1 | 40.2 ± 0.5 | 43.1 ± 2.2 | 34.1 ± 0.2 | 5 | 1.86M (≈48) |
| Big network retrained on everything (ceiling, breaks rules) | 64.9 ± 2.6 | 55.8 ± 0.2 | 64.9 ± 4.1 | 55.8 ± 0.4 | 4 | 46.88M (≈1221) |
