"""Fetch the first N rows of each of the 45 BASE categories only (never lesson categories). Usage: python3 download_base.py N OUTDIR"""
import json, os, struct, subprocess, sys, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
N = int(sys.argv[1]); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"
base = json.load(open("/mnt/project-files/cl-poc/data/split.json"))["base"]
def fetch(cat):
    out = os.path.join(OUT, cat.replace(" ", "_") + ".npy")
    if os.path.exists(out): return
    url = URL.format(urllib.parse.quote(cat))
    head = subprocess.run(["curl", "-sf", "-r", "0-255", url], capture_output=True, check=True).stdout
    assert head[:6] == b"\x93NUMPY"
    hlen = struct.unpack("<H", head[8:10])[0] + 10
    raw = subprocess.run(["curl", "-sf", "-r", f"{hlen}-{hlen + N*784 - 1}", url], capture_output=True, check=True).stdout
    arr = np.frombuffer(raw, dtype=np.uint8); arr = arr[: (len(arr)//784)*784].reshape(-1, 784)
    np.save(out + ".tmp.npy", arr); os.rename(out + ".tmp.npy", out); print(cat, arr.shape, flush=True)
with ThreadPoolExecutor(8) as ex: list(ex.map(fetch, base))
print("done")
