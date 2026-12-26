# omnilearn: continual learning with frozen experts and a retrained router

A small working system that learns new skills one lesson at a time without forgetting old ones,
and three proofs of concept that show it, built to run on an ordinary computer's processor.

## The idea

- A **shared base** network, trained once and then frozen, turns every input into 128 numbers that describe it.
- Each new **lesson** is a group of related categories (for example animals: cat, dog, horse, cow, pig).
- For each lesson, a new small **expert** learns to tell that lesson's categories apart, using all of the lesson's
  examples. It can also answer "not one of mine". Then it is frozen and never trained again.
- After each lesson the examples are thrown away except a few **saved examples** per category.
- A small **router** is retrained from scratch on the saved examples of every lesson so far. It learns only
  *which lesson* an input belongs to. The expert for that lesson names the category.
- The final answer weighs the router's belief in each lesson by that lesson's expert's belief in each category,
  so if the top expert says "not one of mine", the next lesson's expert can win.

Every update costs the same: one new expert and one router, each trained for a fixed number of steps.

## The three proofs of concept

| | What it is | Where |
|---|---|---|
| 1 | **Live doodle demo.** Teach 8 themed lessons of 5 doodle categories to a plain network and to this system side by side, quiz both, draw your own doodle and see each system's answer. Everything trains in the browser. | `demo/index.html` |
| 2 | **60 lessons in a row.** 300 Quick, Draw! categories as 60 lessons of 5, grouped two ways (look-alike and random), against a plain network, a plain network practising on the same saved drawings, a network trained only on the saved drawings, and one big model trained on everything (the ceiling). | `src/long_run.py` |
| 3 | **Four very different skills.** Handwritten digits, clothing photos, doodles and spoken digits (as spectrograms), one after another, same comparisons. | `src/skills.py` |

Results are in `RESULTS.md` and `results/*.json`.

## Setup

CPU only. Python 3.11+.

```bash
python3 -m pip install torch torchvision numpy efficientnet_pytorch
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

## Files

- `src/common.py`: data loading and the shared base network (4 convolution layers, 128 outputs, ~240k weights)
- `src/download.py`: fetches part of each Quick, Draw! category with HTTP range requests; fixes the 45/300 base/lesson split (`data/split.json`)
- `src/train_base.py`, `src/feat_norm.py`: the shared base
- `src/long_run.py`, `src/long_run_parts.py`: proof 2 and the training helpers
- `src/skills_data.py`, `src/skills.py`: proof 3
- `src/export_demo.py`, `src/build_results.py`: files for the demo page
- `demo/model.js`: the base and small networks in plain JavaScript, with Adam training
- `demo/index.html`: the demo page

## Environment notes

- Network: PyPI, GitHub (including releases and raw files) and Google Cloud Storage are reachable.
  download.pytorch.org, huggingface.co and www.cs.toronto.edu (CIFAR-100) are blocked in the build environment.
- `data/` and `weights/` are not committed. Logs are not committed; result JSON files are.
