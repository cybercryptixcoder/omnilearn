# One consistent table (test rows, lesson 60 = all 300 categories)

Mean over runs (seeds x groupings run), 95% interval over seeds. Memory = every number the learner holds at lesson 60 (summaries, saved features, weights) x 4 bytes, divided by 784 bytes (one raw 28x28 drawing) and by 300 categories.

| Method | look-alike @30 | look-alike @60 | random @30 | random @60 | runs | memory, drawings/cat | flags |
|---|---|---|---|---|---|---|---|
| Big network retrained on everything (ceiling, breaks the rules) | 64.9 ± 2.6 | 55.8 ± 0.2 | 64.9 ± 4.1 | 55.8 ± 0.4 | 7 | 797 | keeps more training rows than allowed |
| Network trained on 20 saved drawings/cat | 46.0 ± 4.9 | 36.9 ± 0.8 | 45.7 ± 4.2 | 36.9 ± 0.7 | 6 | 15 | none |
| Experts + router on 20 saved drawings/cat (Dec 26 PoC) | 50.7 ± 5.2 | 40.3 ± 0.7 | 43.9 ± 4.5 | 34.1 ± 0.4 | 6 | 32 | none |
| Network trained on 44 saved drawings/cat (= memory of Gaussians + experts) | 51.2 ± 5.6 | 42.5 ± 0.2 | 51.0 ± 4.5 | 42.5 ± 0.4 | 6 | 31 | none |
| Experts + router on 44 saved drawings/cat (= memory of Gaussians + experts) | 53.5 ± 4.8 | 43.4 ± 0.5 | – | – | 3 | 47 | none |
| Network trained on 148 saved drawings/cat (= memory of statistics head) | 57.5 ± 4.5 | 48.4 ± 0.4 | 57.5 ± 4.6 | 48.4 ± 0.2 | 6 | 99 | none |
| Shared-covariance LDA (no drawings) | 50.3 ± 2.7 | 40.4 ± 0.0 | 49.1 ± 2.7 | 40.4 ± 0.0 | 8 | 2 | keeps more training rows than allowed |
| Statistics head, D=2048 (integrator) | 59.2 ± 1.8 | 48.1 ± 0.0 | 58.4 ± 2.0 | 48.1 ± 0.0 | 10 | 97 | none |
| Ridge router, D=6144 (router stream) | – | – | – | – | 0 | – | none |
| Gaussians + experts (mechanisms stream) | 63.3 ± 5.0 | 54.4 ± 0.1 | 62.9 ± 4.7 | 54.0 ± 0.0 | 6 | 29 | none |
| **-- richer read-out of the same base (640 numbers) --** | | | | | | | |
| Big network retrained on everything (ceiling) | 68.0 | 58.7 | – | – | 1 | 3941 | keeps more training rows than allowed |
| Network trained on 236 saved drawings/cat (= memory of ridge router) | 62.0 ± 20.5 | 53.6 ± 0.7 | – | – | 2 | 776 | none |
| Ridge router, D=6144 (router stream) | 65.7 ± 4.7 | 55.3 ± 0.0 | 65.9 ± 4.4 | 55.3 ± 0.0 | 6 | 772 | none |
| **-- newest base v1_mlp_2m (same size and cost as v1) --** | | | | | | | |
| Big network retrained on everything (ceiling) | 70.8 | 61.6 | – | – | 1 | 797 | keeps more training rows than allowed |
| Statistics head, D=2048 | 64.6 ± 5.2 | 53.8 ± 0.0 | 64.7 ± 4.7 | 53.8 ± 0.0 | 6 | 97 | none |
| Network trained on 44 saved drawings/cat (= memory of Gaussians + experts) | 57.2 ± 5.4 | 48.1 ± 0.3 | – | – | 3 | 31 | none |
| Experts + router on 44 saved drawings/cat | 60.1 | 48.8 | – | – | 1 | 47 | none |
| Gaussians + experts | 68.3 ± 4.7 | 60.1 ± 0.1 | 68.2 ± 4.5 | 59.7 ± 0.0 | 6 | 29 | none |
