Saved drawings per category: 5 (methods that keep none ignore this). Split: test. Mean of seeds, 95% interval.

| Method | look-alike @30 | look-alike @60 | random @30 | random @60 | seeds | numbers held at the end (as saved drawings per category) |
|---|---|---|---|---|---|---|
| Plain network (forgets) | 2.9 ± 0.2 | 1.3 ± 0.2 | 3.1 ± 0.1 | 1.5 ± 0.0 | 5 | 0.11M (≈3) |
| Class means only | 44.2 ± 2.3 | 35.3 ± 0.0 | 43.5 ± 1.6 | 35.3 ± 0.0 | 5 | 0.04M (≈1) |
| Shared-covariance LDA | 50.3 ± 2.7 | 40.4 ± 0.0 | 49.1 ± 2.7 | 40.4 ± 0.0 | 4 | 0.09M (≈2) |
| Plain network practising on saved drawings | 26.0 ± 3.6 | 19.0 ± 1.1 | 22.0 ± 2.2 | 16.5 ± 0.8 | 5 | 0.30M (≈8) |
| Network trained on saved drawings only | 33.8 ± 1.4 | 25.7 ± 0.7 | 32.4 ± 2.0 | 25.6 ± 0.8 | 5 | 0.30M (≈8) |
| Experts + router (repo, Dec 26 PoC) | 43.1 ± 1.9 | 33.6 ± 0.4 | 31.8 ± 1.6 | 24.7 ± 0.5 | 5 | 1.28M (≈33) |
| Big network retrained on everything (ceiling, breaks rules) | 64.9 ± 2.6 | 55.8 ± 0.2 | 64.9 ± 4.1 | 55.8 ± 0.4 | 4 | 46.88M (≈1221) |
