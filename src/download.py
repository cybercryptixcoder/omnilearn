"""Downloads part of Google's Quick, Draw! dataset (28x28 doodle bitmaps).

Each category is one .npy file on Google Cloud Storage. Instead of whole files
(~100 MB each) we fetch only the first rows with an HTTP range request.
Split (fixed seed): 45 categories train the shared base; the other 300 are
the categories that arrive later as tasks. The base never sees them.

Usage: python3 src/download.py
"""
import json, os, random, struct, subprocess, sys, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "quickdraw"); os.makedirs(DATA, exist_ok=True)
URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"
BASE_N, TASK_N = 4000, 1500  # drawings per category kept

cats = [c.strip() for c in open(os.path.join(ROOT, "data", "categories.txt")) if c.strip()]
rng = random.Random(0); shuffled = cats[:]; rng.shuffle(shuffled)
split = {"base": sorted(shuffled[:45]), "tasks": shuffled[45:]}  # task order = arrival order
json.dump(split, open(os.path.join(ROOT, "data", "split.json"), "w"), indent=1)

def fetch(cat, n):
    out = os.path.join(DATA, cat.replace(" ", "_") + ".npy")
    if os.path.exists(out): return
    url = URL.format(urllib.parse.quote(cat))
    head = subprocess.run(["curl", "-sf", "-r", "0-255", url], capture_output=True, check=True).stdout
    hlen = struct.unpack("<H", head[8:10])[0] + 10  # npy v1 header length
    raw = subprocess.run(["curl", "-sf", "-r", f"{hlen}-{hlen + n*784 - 1}", url],
                         capture_output=True, check=True).stdout
    arr = np.frombuffer(raw, dtype=np.uint8)
    arr = arr[: (len(arr)//784)*784].reshape(-1, 784)
    np.save(out, arr)

jobs = [(c, BASE_N) for c in split["base"]] + [(c, TASK_N) for c in split["tasks"]]
with ThreadPoolExecutor(16) as ex:
    list(ex.map(lambda j: fetch(*j), jobs))
print("done", len(os.listdir(DATA)), "categories")
