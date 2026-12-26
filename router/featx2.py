"""Richer read-outs from the SAME frozen base (no retraining): pool several layers several ways.
Writes data/feats_<name>.pt = {category: (1500, dim) tensor}, normalised with mean/std measured on the
45 base categories only (same rule as feat_norm.py). Usage: python3 featx.py"""
import json, os, sys, numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get("THREADS", 2)))
SRC = "/mnt/project-files/cl-poc"; OUT = "/home/user/work/data"
sys.path.insert(0, f"{SRC}/src")
from common import Base
base = Base(); base.load_state_dict(torch.load(f"/home/user/work/weights/base.pt")); base.eval()
split = json.load(open(f"{OUT}/split.json"))
def load(c, n): return np.load(f"{SRC}/data/quickdraw/{c.replace(' ', '_')}.npy")[:n]

@torch.no_grad()
def readouts(a, bs=1500):
    outs = []
    for i in range(0, len(a), bs):
        x = torch.tensor(a[i:i + bs], dtype=torch.float32).view(-1, 1, 28, 28) / 255.0
        h1 = F.relu(base.c1(x)); p1 = F.max_pool2d(h1, 2)          # 32 x14x14
        h2 = F.relu(base.c2(p1)); p2 = F.max_pool2d(h2, 2)         # 64 x7x7
        h3 = F.relu(base.c3(p2)); h4 = F.relu(base.c4(h3))         # 128x7x7 each
        r = {
            "gap4": h4.mean((2, 3)),                                # = the current 128 features
            "gmp4": h4.amax((2, 3)),
            "gap3": h3.mean((2, 3)), "gmp3": h3.amax((2, 3)),
            "gap2": h2.mean((2, 3)), "gmp2": h2.amax((2, 3)),
            "g4a": F.adaptive_avg_pool2d(h4, 3).flatten(1), "g4m": F.adaptive_max_pool2d(h4, 3).flatten(1),
            "g3a": F.adaptive_avg_pool2d(h3, 3).flatten(1), "g2a": F.adaptive_avg_pool2d(h2, 3).flatten(1),
        }
        outs.append(r)
    return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}

M = ["gap4", "gmp4", "gap3", "gmp3", "gap2", "gmp2"]
combos = {"grid4": M + ["g4a"],                      # 1792
          "grid43": M + ["g4a", "g3a", "g2a"]}  # 3520
# normalisation from base categories
B = [readouts(load(c, 500)) for c in split["base"]]
stats = {}
for name, parts in combos.items():
    Z = torch.cat([torch.cat([b[p] for p in parts], 1) for b in B]); stats[name] = (Z.mean(0), Z.std(0) + 1e-3)
res = {name: {} for name in combos}
for i, c in enumerate(split["tasks"]):
    r = readouts(load(c, 1500))
    for name, parts in combos.items():
        m, s = stats[name]; res[name][c] = ((torch.cat([r[p] for p in parts], 1) - m) / s).half()
    if i % 50 == 0: print(i, flush=True)
for name in combos:
    torch.save(res[name], f"{OUT}/feats_{name}.pt"); print(name, next(iter(res[name].values())).shape)
