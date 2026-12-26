# One consistent table (test rows, lesson 60 = all 300 categories)

Mean over runs (seeds x groupings run), 95% interval over seeds. Memory = every number the learner holds at lesson 60 (summaries, saved features, weights) x 4 bytes, divided by 784 bytes (one raw 28x28 drawing) and by 300 categories.

| Method | look-alike @30 | look-alike @60 | random @30 | random @60 | runs | memory, drawings/cat | flags |
|---|---|---|---|---|---|---|---|
| Big network retrained on everything (ceiling, breaks the rules) | 64.9 ± 2.6 | 55.8 ± 0.2 | 64.9 ± 4.1 | 55.8 ± 0.4 | 7 | 797 | keeps more training rows than allowed |
| Network trained on 20 saved drawings/cat | 45.9 ± 1.8 | 36.9 ± 0.3 | 44.9 ± 2.0 | 36.9 ± 0.3 | 10 | 15 | none |
| Experts + router on 20 saved drawings/cat (Dec 26 PoC) | 50.5 ± 2.1 | 40.2 ± 0.5 | 43.1 ± 2.2 | 34.1 ± 0.2 | 10 | 32 | none |
| Network trained on 44 saved drawings/cat (= memory of Gaussians + experts) | 51.2 ± 5.6 | 42.5 ± 0.2 | 51.0 ± 4.5 | 42.5 ± 0.4 | 6 | 31 | none |
| Experts + router on 44 saved drawings/cat (= memory of Gaussians + experts) | 53.5 ± 4.8 | 43.4 ± 0.5 | – | – | 3 | 47 | none |
| Network trained on 148 saved drawings/cat (= memory of statistics head) | 57.5 ± 4.5 | 48.4 ± 0.4 | 57.5 ± 4.6 | 48.4 ± 0.2 | 6 | 99 | none |
| Shared-covariance LDA (no drawings) | 50.3 ± 2.7 | 40.4 ± 0.0 | 49.1 ± 2.7 | 40.4 ± 0.0 | 8 | 2 | keeps more training rows than allowed |
| Statistics head, D=2048 (integrator) | 59.2 ± 1.8 | 48.1 ± 0.0 | 58.4 ± 2.0 | 48.1 ± 0.0 | 10 | 97 | none |
| Ridge router, D=6144 (router stream) | 62.9 ± 4.6 | 52.1 ± 0.0 | 62.8 ± 4.2 | 52.1 ± 0.0 | 6 | 718 | none |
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
| **-- residual base res_mlp (776k weights, about 3x v1's browser cost) --** | | | | | | | |
| Big network retrained on everything (ceiling) | 73.1 | 64.6 | – | – | 1 | 797 | keeps more training rows than allowed |
| Statistics head, D=2048 | 67.8 ± 4.5 | 57.6 ± 0.0 | 68.1 ± 4.8 | 57.6 ± 0.0 | 6 | 97 | none |
| Network trained on 44 saved drawings/cat (= memory of Gaussians + experts) | 60.2 ± 4.1 | 51.6 ± 0.2 | – | – | 3 | 31 | none |
| Gaussians + experts | 71.1 ± 4.0 | 63.3 ± 0.1 | 71.0 ± 4.7 | 62.9 ± 0.0 | 6 | 29 | none |
| **-- res_mlp_3m (same network as res_mlp, trained twice as long; same browser cost) --** | | | | | | | |
| Big network retrained on everything (ceiling) | 73.8 | 65.2 | – | – | 1 | 797 | keeps more training rows than allowed |
| Network trained on 44 saved drawings/cat (= memory of Gaussians + experts) | 61.5 ± 4.5 | 52.7 ± 0.1 | – | – | 3 | 31 | none |
| Gaussians + experts | 71.9 ± 4.1 | 64.3 ± 0.1 | 71.8 ± 4.8 | 63.8 ± 0.1 | 6 | 29 | none |
| **-- res_big_3m (1.2M weights, 160 numbers, ~1.4x the browser cost) --** | | | | | | | |
| Big network retrained on everything (ceiling) | 74.3 | 65.8 | – | – | 1 | 994 | keeps more training rows than allowed |
| Network trained on 44 saved feature rows/cat (= memory of Gaussians + experts) | 62.3 ± 3.8 | 53.4 ± 0.7 | – | – | 3 | 38 | none |
| Gaussians + experts | 72.6 ± 4.1 | 65.3 ± 0.2 | 72.7 ± 4.5 | 64.7 ± 0.1 | 6 | 36 | none |
| **-- newest base with 4 varied copies per drawing (learning and answering) --** | | | | | | | |
| Big network retrained on everything, same copies (ceiling) | 72.5 | 63.5 | – | – | 1 | 3932 | keeps more training rows than allowed |
| Network on 29 saved drawings/cat, same copies (= same memory) | 57.3 ± 4.8 | 48.3 ± 0.4 | – | – | 3 | 29 as raw drawings (97 as the 5 stored views) | none |
| Gaussians + experts + copies + lesson term (mechanisms) | 69.3 ± 4.7 | 61.3 ± 0.0 | 69.2 ± 4.5 | 60.8 ± 0.1 | 6 | 29 | none |
| **-- residual base with 4 varied copies per drawing --** | | | | | | | |
| Big network retrained on everything, same copies (ceiling) | 74.2 | 65.7 | – | – | 1 | 3932 | keeps more training rows than allowed |
| Network on 29 saved drawings/cat, same copies (= same memory) | 59.4 ± 3.6 | 50.6 ± 1.0 | – | – | 3 | 29 as raw drawings (97 as the 5 stored views) | none |
| Gaussians + experts + copies + lesson term (mechanisms) | 71.6 ± 3.8 | 64.0 ± 0.1 | 71.6 ± 4.8 | 63.5 ± 0.1 | 6 | 29 | none |
