"""Exports what the browser demo needs into demo/data.js:
base weights (float16), feature normalisation, and real Quick, Draw! drawings
for 8 themed lessons of 5 categories (10 to teach + 20 to quiz each), with their base features
precomputed by this same base so the page doesn't have to run it 720 times.
None of the 24 is a base category."""
import base64, json, numpy as np, torch
from common import *

LESSONS = [("Animals", ["cat", "dog", "horse", "cow", "pig"]),
           ("Vehicles", ["car", "bicycle", "bus", "truck", "helicopter"]),
           ("Food", ["apple", "banana", "pizza", "ice cream", "hamburger"]),
           ("Furniture", ["chair", "couch", "bed", "door", "ladder"]),
           ("Weather and sky", ["moon", "lightning", "snowflake", "tornado", "umbrella"]),
           ("Music", ["guitar", "piano", "drums", "trumpet", "saxophone"]),
           ("Clothes", ["hat", "sock", "t-shirt", "pants", "shoe"]),
           ("Body", ["hand", "foot", "ear", "nose", "mouth"])]
CATS = [c for _, g in LESSONS for c in g]
TEACH, QUIZ = 30, 20
assert not set(CATS) & set(split()["base"])
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
base = load_base(); norm = torch.load(os.path.join(WEIGHTS, "feat_norm.pt"))
sd = {k: v.numpy().astype(np.float16) for k, v in base.state_dict().items()}
rng = np.random.RandomState(1)
imgs, feats = [], []
for c in CATS:
    a = load_cat(c, 1500)[1300:]        # drawings 1300+ (the long run uses rows 0-1499; separate seed)
    a = a[rng.permutation(len(a))[:TEACH + QUIZ]]
    imgs.append(a); feats.append(((features(base, a) - norm["mean"]) / norm["std"]).numpy())
imgs = np.concatenate(imgs); feats = np.concatenate(feats).astype(np.float16)
q = np.round(imgs / 17).astype(np.uint8)  # 0..15
packed = (q[:, 0::2] << 4) | q[:, 1::2]
out = {"cats": CATS, "lessons": [[n, [CATS.index(c) for c in g]] for n, g in LESSONS], "teach": TEACH, "quiz": QUIZ,
       "w": {k: {"shape": list(v.shape), "d": b64(v)} for k, v in sd.items()},
       "mean": b64(norm["mean"].numpy().astype(np.float32)), "std": b64(norm["std"].numpy().astype(np.float32)),
       "img": b64(packed), "feat": b64(feats)}
open(os.path.join(ROOT, "demo", "data.js"), "w").write("const DEMO=" + json.dumps(out) + ";\n")
# test vector for checking the browser base against PyTorch
np.save(os.path.join(ROOT, "demo", "_check_img.npy"), imgs[:3])
print("features of first 3 (first 5 dims):", feats[:3, :5])
print("size KB", os.path.getsize(os.path.join(ROOT, "demo", "data.js")) // 1024)
