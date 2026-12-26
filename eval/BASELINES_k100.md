Saved drawings per category: 100 (methods that keep none ignore this). Split: test. Mean of seeds, 95% interval.

| Method | look-alike @30 | look-alike @60 | random @30 | random @60 | seeds | numbers held at the end (as saved drawings per category) |
|---|---|---|---|---|---|---|
| Plain network (forgets) | 2.9 ± 0.2 | 1.3 ± 0.2 | 3.1 ± 0.1 | 1.5 ± 0.0 | 5 | 0.11M (≈3) |
| Class means only | 44.2 ± 2.3 | 35.3 ± 0.0 | 43.5 ± 1.6 | 35.3 ± 0.0 | 5 | 0.04M (≈1) |
| Shared-covariance LDA | 50.3 ± 2.7 | 40.4 ± 0.0 | 49.1 ± 2.7 | 40.4 ± 0.0 | 4 | 0.09M (≈2) |
| Plain network practising on saved drawings | 52.0 ± 2.7 | 42.7 ± 0.5 | 49.6 ± 2.5 | 40.6 ± 0.4 | 5 | 3.98M (≈104) |
| Network trained on saved drawings only | 55.8 ± 1.7 | 46.7 ± 0.1 | 54.9 ± 2.0 | 46.6 ± 0.1 | 5 | 3.98M (≈104) |
| Experts + router (repo, Dec 26 PoC) | 56.0 ± 1.9 | 46.1 ± 0.2 | 52.4 ± 2.0 | 43.2 ± 0.2 | 5 | 4.96M (≈129) |
| Big network retrained on everything (ceiling, breaks rules) | 64.9 ± 2.6 | 55.8 ± 0.2 | 64.9 ± 4.1 | 55.8 ± 0.4 | 4 | 46.88M (≈1221) |
