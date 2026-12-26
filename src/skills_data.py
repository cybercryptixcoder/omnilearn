"""Proof 3 data: four very different skills turned into 28x28 pictures.
  digits    MNIST handwritten digits (Google Cloud Storage copy used by Keras)
  clothing  Fashion-MNIST clothing photos (same source)
  doodles   10 Quick, Draw! categories
  sounds    Free Spoken Digit Dataset recordings (GitHub), drawn as spectrograms
Writes data/skills/skills.npz with x (N,784 uint8), y (class 0-9), skill (0-3), test (bool)."""
import glob, gzip, os, wave, numpy as np
from common import *
D = os.path.join(DATA, "skills"); NTR, NTE = 1200, 300
rng = np.random.RandomState(0)
def take(x, y, n):
    out = [], []
    for c in range(10):
        i = np.where(y == c)[0]; i = i[rng.permutation(len(i))[:n]]; out[0].append(x[i]); out[1].append(y[i])
    return np.concatenate(out[0]), np.concatenate(out[1])
parts = []
m = np.load(os.path.join(D, "mnist.npz"))
for tr, n in ((1, NTR), (0, NTE)):
    k = "train" if tr else "test"; x, y = take(m[f"x_{k}"].reshape(-1, 784), m[f"y_{k}"], n); parts.append((x, y, 0, not tr))
idx = lambda f, off: np.frombuffer(gzip.open(os.path.join(D, f)).read(), np.uint8, offset=off)
fx, fy = idx("fashion-train-images-idx3-ubyte.gz", 16).reshape(-1, 784), idx("fashion-train-labels-idx1-ubyte.gz", 8)
tx, ty = idx("fashion-t10k-images-idx3-ubyte.gz", 16).reshape(-1, 784), idx("fashion-t10k-labels-idx1-ubyte.gz", 8)
parts += [(*take(fx, fy, NTR), 1, False), (*take(tx, ty, NTE), 1, True)]
DOODLES = split()["tasks"][:10]
for c, cat in enumerate(DOODLES):
    a = load_cat(cat); parts += [(a[:NTR], np.full(NTR, c), 2, False), (a[NTR:NTR + NTE], np.full(NTE, c), 2, True)]
def spec(path):  # 1 s of audio -> 28 frequency bands x 28 time steps, log power
    w = wave.open(path); s = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
    s = np.pad(s, (0, max(0, 8000 - len(s))))[:8000]; s = s / (np.abs(s).max() + 1e-6)
    fr = np.lib.stride_tricks.sliding_window_view(s, 256)[::277][:28] * np.hanning(256)
    p = np.abs(np.fft.rfft(fr, axis=1)) ** 2                    # (28 frames, 129 freqs)
    edges = np.geomspace(2, 129, 29).astype(int)
    b = np.stack([p[:, edges[i]:max(edges[i] + 1, edges[i + 1])].mean(1) for i in range(28)], 0)  # (28 bands, 28 t)
    b = np.log(b + 1e-4); b = (b - b.min()) / (b.max() - b.min() + 1e-6)
    return (np.flipud(b) * 255).astype(np.uint8).reshape(784)
sx, sy, st = [], [], []
for f in sorted(glob.glob(os.path.join(D, "fsdd_src", "fsdd", "recordings", "*.wav"))):
    d, spk, i = os.path.basename(f)[:-4].split("_"); sx.append(spec(f)); sy.append(int(d)); st.append(int(i) < 5)
sx, sy, st = np.array(sx), np.array(sy), np.array(st)
parts += [(sx[~st], sy[~st], 3, False), (sx[st], sy[st], 3, True)]
x = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts]).astype(np.int64)
skill = np.concatenate([np.full(len(p[0]), p[2]) for p in parts]); test = np.concatenate([np.full(len(p[0]), p[3]) for p in parts])
np.savez_compressed(os.path.join(D, "skills.npz"), x=x, y=y, skill=skill, test=test, doodles=np.array(DOODLES))
for s in range(4): print(["digits", "clothing", "doodles", "sounds"][s], "train", ((skill == s) & ~test).sum(), "test", ((skill == s) & test).sum())
