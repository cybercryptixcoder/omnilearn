# omnilearn: a model that keeps learning new things without forgetting

omnilearn learns doodles one lesson at a time. Each lesson teaches it a few new kinds of drawing. It never keeps the
drawings, it never overwrites what it learned before, and every lesson costs the same however many came before.
It runs on an ordinary processor, and the app runs it entirely in your browser.

## Try it

**In your browser:** open `app/index.html` through any static web server, for example

```bash
cd app && python3 -m http.server 8000      # then open http://localhost:8000/index.html
```

Everything the page needs is in `app/` (the engine, the frozen base's weights and the built-in lesson drawings are in
`app/app_data.js`, about 9 MB). It is also published privately as a claude.ai page.

What you can do there:
- **Draw** anything and see what it thinks, next to what two rivals think.
- **Teach** any of 18 lesson packs (5 kinds of doodle each), one at a time or all at once, and **quiz** it on drawings it
  never saw.
- **Make your own lesson:** name up to five things and draw each a few times; it learns them in one step.
- **Correct** a wrong answer from a single drawing.
- **Forget** one thing exactly, without touching the rest.
- Watch an **ordinary network** forget everything but the newest lesson, and a **fair rival** that keeps real drawings
  in the same memory.

Only two things are precomputed: the frozen base network, and its 128 numbers for each built-in drawing. Every summary,
every expert and both rivals train live in the page.

## How it works

```
drawing (28x28) -> frozen base network -> 128 numbers
                     |
                     +-> one compact bell-shaped summary per category (average + 16 main spreads, square-root space)
                     |     "which category explains this drawing best?"
                     +-> one small frozen expert network per lesson
                           "which of my lesson's categories is it?"
                     answer = 0.5 x log p(category | summaries) + 2 x log p(category | its lesson's expert)
```

- **Frozen base.** A small residual convolutional network (776k weights, about 100-140 ms per drawing in a browser),
  trained once on 45 kinds of doodle that never appear in a lesson (30,000 drawings each, with an extra projection
  layer during training that is then thrown away).
- **Per-category summaries.** For each category: its average and its 16 strongest directions of variation, in a
  square-root space where the base's numbers look bell-shaped; every other direction borrows a spread pooled over all
  categories. Adding a category never changes another one, and forgetting one deletes its summary exactly.
- **Lesson experts.** Each lesson trains one small network (128 -> 128 -> its categories) on its own drawings, then
  freezes it.
- **What is kept after a lesson:** the summaries and the experts. That is 2,192 numbers per category plus 17,157 per
  lesson, about the size of 29 drawings per category. No drawings are kept.

**What is known and what is new here.** Per-category Gaussian summaries on a frozen network are a known family of
methods (FeCAM, 2023; also KLDA). The closed-form "random features + ridge" memory used as a reference is also known
(RanPAC, 2023; ACIL, 2022). What this build adds is putting the summaries together with frozen per-lesson experts,
testing every claim at equal memory against rivals that keep real drawings, and running the whole thing live in a
browser.

## Results

All numbers are real runs from Dec 26 2026, checked independently by the night's evaluation stream (3 to 6 seeds,
test drawings never used for tuning, memory measured and compared at equal size). Details: `RESULTS.md` and
`docs/night/eval-VERIFIED.md`.

**60 lessons, 300 doodle categories, accuracy on all 300 after lesson 60.** "Drawings' worth" = stored numbers x 4
bytes / 784 bytes per drawing, per category.

| System | Look-alike lessons | Random lessons | Kept per category |
|---|---|---|---|
| **omnilearn (the app's configuration)** | **63.3%** | **62.9%** | 29 drawings' worth, no drawings |
| omnilearn + 4 varied copies per drawing (5x the base passes per answer; not in the app) | **64.0%** | **63.5%** | 29 drawings' worth, no drawings |
| A network keeping real drawings in the same memory (replay) | 51.6% | | 44 saved drawings (as base features), 31 drawings' worth |
| Same, with the same 4 varied copies | 50.6% | | 29 saved drawings (as base features) |
| Retraining one network on every drawing at once (breaks the rules; the ceiling) | 64.6-66.0% | | everything |
| Same ceiling with the same varied copies | 65.7% | | everything |
| The system at the start of the night (experts + retrained router) | 40.3% | 34.1% | 20 saved drawings |

**Four very different skills in a row** (handwritten digits, clothing photos, doodles, spoken digits): **92.7%** after
all four, against 92.6-93.2% for retraining on all four at once, keeping no drawings.

**In the browser, 18 packs, 90 categories** (quiz on held-out drawings, `node app/test_engine.js`): omnilearn
**78.9%**, a network keeping 93 real drawings per category (exactly the same stored numbers, 1,071,360 vs 1,071,732)
71.9%, an ordinary network that keeps nothing 7.8%.

In one line: it stays about 1.5 to 2.5 points under retraining on everything, without keeping a single drawing, and it
beats spending the same memory on saved drawings by 12 to 13 points.

## Honest limits

- **It does not beat retraining on everything.** It gets close to it; it is not above it.
- **No edge when a lesson brings only a handful of drawings.** With 5 or 10 drawings per category, simply keeping those
  drawings is cheaper than the summaries and does as well (5 per category: 32.9% vs 33.6%; 10: 41.0% vs 40.4%;
  ceiling 35.0% and 41.8%). The advantage is for lessons with many drawings. Teaching your own lesson in the app works
  well, but it is not a demonstration of an advantage.
- **The base never learns after its first training.** Everything new lives in the summaries and experts on top of it.
  How good the base is sets the limit: the same learner on a smaller base gets 60.1% / 59.7% (ceiling there 61.6%).
- **Doodles only.** The four-skills test is the only check outside doodles; nothing here has been tried on a language
  model yet.
- **Memory grows with the number of categories** (a fixed amount per category and per lesson), while each update costs
  the same.
- **The page's in-app numbers come from one quiz set** of 30 held-out drawings per category; the benchmark table above
  is the careful comparison.

## Repository

- `app/` the app. `engine.js` (base runner for any conv base, summaries + experts, the replay rival, the ordinary
  network, an optional closed-form ridge memory that is off by default, the drawing rasterizer); `index.html`,
  `style.css`, `app.js`, `core.js`, `host.js` the page (built by the night's design stream); `app_data.js` the base and
  built-in drawings; `export_app.py`, `export_graph.py` rebuild `app_data.js`; `node app/test_engine.js` and
  `node app/test_fewshot.js` check the engine.
- `mechanisms/statfuse.py` the final learner, for the benchmark.
- `bench/bench.py` the shared scorer used by every stream; `bench/analytic_rf.py` the closed-form reference;
  `bench/results/` its outputs; `bench/negative/` things that did not help.
- `src/` data download, the first base, the earlier proofs, `proof3_statfuse.py` (four skills), `big_ceiling.py`
  (the retrain-everything ceiling), `multi_feats.py`, `exp_augmentation.py`.
- `results/` result files; `results/omnilearn_results.json` feeds the app's charts.
- `experiments/` tried and dropped (a base co-trained on Omniglot).
- `docs/night/` each stream's findings from the night, and the evaluation stream's verified claims
  (`eval-VERIFIED.md`), one consistent table (`eval-CONSISTENT_TABLE.md`) and chart data (`eval-CHARTS.json`).

## Setup (data and the first base)

CPU only. Python 3.11+.

```bash
python3 -m pip install torch numpy
mkdir -p data weights
curl -o data/categories.txt https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt
cd src
python3 download.py          # first 1,500 (lesson categories) or 4,000 (base categories) drawings of each of 345 categories, ~470 MB
python3 train_base.py        # trains the first base on 45 categories that never appear in a lesson (~5 min)
python3 feat_norm.py         # mean and spread of base features, measured on those 45 categories
python3 long_run.py --groups lookalike --k 20   # the original proof (also --groups random, --k 5/20/100, --tasks)
```

Benchmark any learner: `python3 bench/bench.py mechanisms/statfuse.py --feats <features file>` (a learner has
`make(n, dim)`, `learn(X, Y, lesson)`, `predict(X)`).

Four-skills data (all from public mirrors):

```bash
cd data/skills
curl -O https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -o fashion-$f.gz https://storage.googleapis.com/tensorflow/tf-keras-datasets/$f.gz; done
git clone --depth 1 https://github.com/Jakobovski/free-spoken-digit-dataset fsdd_src/fsdd
cd ../../src && python3 skills_data.py && python3 skills.py --k 20 --export
```

The residual base was trained by the night's base stream (`ResBase` in its `lib.py`); its exported weights are inside
`app/app_data.js`. Raw data and training weights are not committed.
