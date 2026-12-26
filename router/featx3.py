"""'multi' read-out (global mean + max of base layers 2-4, 640 numbers) with augmented copies.
Train rows 0-1199: 4 versions each: original, mirror, shifted, mirror+shifted (shift up to 2 px each way).
Test rows 1200-1499: original and mirror (for test-time averaging).
Normalised with mean/std of the original 45 base categories (no lesson data). Writes data/aug_multi.pt."""
import json, os, sys, numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
SRC = "/mnt/project-files/cl-poc"; OUT = "/home/user/work/data"
sys.path.insert(0, f"{SRC}/src")
from common import Base
base = Base(); base.load_state_dict(torch.load("/home/user/work/weights/base.pt")); base.eval()
split = json.load(open(f"{OUT}/split.json"))
def load(c, n): return np.load(f"{SRC}/data/quickdraw/{c.replace(' ', '_')}.npy")[:n]

@torch.no_grad()
def multi(x):
    h1 = F.relu(base.c1(x)); p1 = F.max_pool2d(h1, 2); h2 = F.relu(base.c2(p1)); p2 = F.max_pool2d(h2, 2)
    h3 = F.relu(base.c3(p2)); h4 = F.relu(base.c4(h3))
    return torch.cat([h4.mean((2, 3)), h4.amax((2, 3)), h3.mean((2, 3)), h3.amax((2, 3)), h2.mean((2, 3)), h2.amax((2, 3))], 1)
def img(a): return torch.tensor(a, dtype=torch.float32).view(-1, 1, 28, 28) / 255.0
def shift(x, g):
    out = torch.empty_like(x)
    dx = torch.randint(-2, 3, (len(x),), generator=g); dy = torch.randint(-2, 3, (len(x),), generator=g)
    for i in range(len(x)): out[i] = torch.roll(x[i], (int(dy[i]), int(dx[i])), (1, 2))
    return out
Z = torch.cat([multi(img(load(c, 500))) for c in split["base"]]); m, s = Z.mean(0), Z.std(0) + 1e-3
g = torch.Generator().manual_seed(0); res = {}
for i, c in enumerate(split["tasks"]):
    x = img(load(c, 1500)); xtr, xte = x[:1200], x[1200:]
    fl = lambda v: v.flip(3)
    tr = torch.stack([multi(xtr), multi(fl(xtr)), multi(shift(xtr, g)), multi(shift(fl(xtr), g))], 1)   # 1200,4,640
    te = torch.stack([multi(xte), multi(fl(xte))], 1)                                                  # 300,2,640
    res[c] = {"tr": ((tr - m) / s).half(), "te": ((te - m) / s).half()}
    if i % 50 == 0: print(i, flush=True)
torch.save(res, f"{OUT}/aug_multi.pt"); print("done")
