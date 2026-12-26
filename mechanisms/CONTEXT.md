# Mechanisms stream: shared context for helpers

Project: omnilearn, continual learning on Quick, Draw! doodles. Code and data live in /mnt/project-files/cl-poc
(read README.md and RESULTS.md there; src/common.py has the base network, src/long_run.py the benchmark loop).

Setup that every method must respect
- A frozen base network (src/common.py `Base`, weights /mnt/project-files/cl-poc/weights/base.pt, trained only on the 45
  "base" categories in data/split.json) turns a 28x28 drawing into 128 numbers. Cached normalised features of the 300
  lesson categories: /home/user/cl/task_feats.pt (dict category -> (1500,128)), normalise with /home/user/cl/feat_norm.pt
  (mean, std). Raw drawings: /mnt/project-files/cl-poc/data/quickdraw/<category>.npy (uint8, N x 784; lesson categories
  have 1500 rows, base categories 4000).
- Rows 0-1199 of each category are training, 1200-1499 test.
- 60 lessons x 5 categories, built by /mnt/project-files/omnilearn-night/mechanisms/bench.py `lessons(kind)` with
  kind "lookalike" or "random" (identical to long_run.py, seed 0). Helpers: lesson_data(L,t), test_upto(L,t).
- Rules: when a lesson arrives its training drawings are available once; afterwards they are thrown away, except k saved
  drawings per category (k = 0, 5, 20 or 100; default 20). Fixed-size summaries (sums, means, covariances) may be kept;
  say exactly what is kept and how many numbers. Cost per update must not grow with the number of lessons seen
  (apart from things that grow with the number of categories, like one column per category).
- Score: accuracy on test drawings of every category taught so far, at lessons 1, 5, 10, 20, 30, 40, 50, 60.

Numbers to beat (seed 0, k=20, accuracy after lesson 60, lookalike / random)
- network trained only on the saved drawings: 36.2 / 36.3
- current system (experts + router, "not one of mine"): 39.9 / 33.3   (router right 42.6% / 28.3%)
- closed-form "analytic" head (random features of base output, running sums G = sum h h^T, Q = sum h y^T, W = (G+lam I)^-1 Q,
  zero saved drawings; equals training on everything at once): 47.9 at D=2048 lookalike (lesson 30: 60.1)
- one MLP retrained on ALL data so far on the frozen base features (the old "ceiling", breaks the rules): 50.4 / 50.3
  (lesson 30: 62.4 / 59.1)
The frozen base is now the limit: anything that only reads the 128 base numbers tops out near 50%.

House rules for helpers
- CPU only, no money, no accounts, no sign-ups. Use only the threads you are given (torch.set_num_threads).
- Never present a number you did not run. Write results to JSON and a short NOTES.md in your own folder.
- Do not use git and do not push; do not call any mcp__hearthbot__ tool. The lead session posts and pushes.
- Do not change files outside your own folder (read anything).
