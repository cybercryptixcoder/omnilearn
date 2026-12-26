# omnilearn: a model that keeps learning new things without forgetting

omnilearn learns doodles one lesson at a time. Each lesson teaches it a few new kinds of drawing. It never keeps the
drawings, it never overwrites what it learned before, and every lesson costs the same no matter how many came before.
Everything runs on an ordinary processor, and the app runs it entirely in your browser.

**The app** (`app/` here, published privately as a claude.ai page by the design stream): draw, teach any of 18 lesson
packs, teach your own things from a few of your own drawings, quiz it, watch an ordinary network forget beside it,
and forget a single thing exactly.

## How it works

```
drawing (28x28) -> frozen base network -> 128 numbers
                     |
                     +-> one compact bell-shaped summary per category (average + main spreads, square-root space)
                     |     "which category explains this drawing best?"
                     +-> one small frozen expert network per lesson
                           "which of my lesson's categories is it?"
                     answer = 0.5 x log p(category | summaries) + 2 x log p(category | its lesson's expert)
```

- **Frozen base.** A small residual convolutional network (776k weights, ~100 ms per drawing in a browser) trained once on
  45 kinds of doodle that never appear in a lesson (30,000 drawings each, 1.5 million drawings seen, with an extra
  projection layer during training that is then thrown away). Built by the night's base stream.
- **Per-category summaries.** For each category: its average and its 16 strongest directions of variation, in a square-root
  space where the base's numbers look bell-shaped; all other directions borrow a spread pooled over all categories.
  Adding a category never changes another one; forgetting one deletes its summary exactly. (Known family: FeCAM, 2023.)
- **Lesson experts.** Your original idea, kept: each lesson trains one small network on its own drawings, then freezes it.
- **What is kept after a lesson:** the summaries and the experts, about the size of 29 drawings per category. No drawings.

A second learner runs beside it for comparison: random features plus a closed-form ridge "memory" (one Gram matrix and one
sum per category), which is exactly what training that head on every drawing at once would give (RanPAC 2023, ACIL 2022).

## Results (real runs, Dec 26 2026; details and caveats in `RESULTS.md`)

| Test | omnilearn now | Old system (experts + retrained router) | Retrain everything at once (breaks the rules) |
|---|---|---|---|
| 60 lessons, 300 doodle categories, look-alike groups, after lesson 60 | **63.4%**, no drawings kept | 40.3% (20 saved drawings per category) | 66.0% |
| same, random groups | **62.9%** | 34.1% | 66.0% |
| same, but the memory spent on saved drawings instead (v1-size base) | – | 48.1% (vs omnilearn 60.1% on that base) | 61.6% on that base |
| Four very different skills (digits, clothing photos, doodles, spoken digits) | **92.7%** | 84.0% | 93.2% |
| In the browser: 18 packs, 90 categories | **78.9%** | network with 60 saved per category (same memory) 70.0%; ordinary network 7.8% | – |

It does not beat retraining on everything; it gets within about 2.5 points of it without keeping a single drawing,
and it beats keeping saved drawings with the same memory by about 12 points.

## Repository

- `app/engine.js` the browser engine (base runner for any conv base, both heads, ordinary network for comparison,
  drawing rasterizer); `app/export_app.py`, `app/export_graph.py` build `app/app_data.js`; `node app/test_engine.js`,
  `node app/test_fewshot.js` check it.
- `bench/bench.py` the shared scorer used by every stream tonight; `bench/analytic_rf.py` the closed-form reference;
  `mechanisms/statfuse.py` the final learner (`SF_NORM_PATH` = the base's feature normalisation).
- `src/` data download, base v1 training, the old proofs, `proof3_final.py`, `multi_feats.py`, `big_ceiling.py`.
- `experiments/` things tried tonight that did not make the final system (Omniglot base, ...), `bench/negative/`.
- `results/omnilearn_results.json` numbers for the app's charts.

## Setup (data and the first base)

CPU only. Python 3.11+.

```bash
python3 -m pip install torch numpy
mkdir -p data weights
curl -o data/categories.txt https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt
cd src
python3 download.py          # first 1,500 (task categories) or 4,000 (base categories) drawings of each of 345 categories, ~470 MB
python3 train_base.py        # trains the shared base on 45 categories that never appear in a lesson (~5 min)
python3 feat_norm.py         # mean and spread of base features, measured on those 45 categories
python3 long_run.py --groups lookalike --k 20   # proof 2 (also --groups random, --k 5/20/100, --tasks)
```

Proof 3 data (all from public mirrors this environment can reach):

```bash
cd data/skills
curl -O https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -o fashion-$f.gz https://storage.googleapis.com/tensorflow/tf-keras-datasets/$f.gz; done
git clone --depth 1 https://github.com/Jakobovski/free-spoken-digit-dataset fsdd_src/fsdd
cd ../../src && python3 skills_data.py && python3 skills.py --k 20 --export
```

Demo files: `python3 export_demo.py` (writes `demo/data.js`), `python3 skills.py --export` (writes `demo/skills.js`),
`python3 build_results.py` (writes `demo/results.json`). Open `demo/index.html` through any static web server.

The stronger base was trained by the night's base stream (branch `night/base` / folder `base/` of the shared notes);
its weights load as `src/common.py` `Base`. Data and weights are not committed.
