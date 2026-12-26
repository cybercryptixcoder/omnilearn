"""Richer read-out of a frozen base (no retraining) + compact Gaussians. Read-out = average and max over space of
layers 2, 3, 4 (640 numbers, like the router stream's 'multi'), square root, then a fixed rotation (PCA) fitted on
BASE-category drawings only, keeping the top `dout` directions. Everything downstream (Gaussians + experts) as statfuse.
Usage: THREADS=4 python3 multiread.py <base_state.pt> <tag> [dout]"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/mnt/project-files/cl-poc/src")
from common import Base
import bench, statfuse as SF
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
wp, tag = sys.argv[1], sys.argv[2]; dout = int(sys.argv[3]) if len(sys.argv) > 3 else 256
split = json.load(open("/home/user/cl/split.json"))
base = Base(); base.load_state_dict(torch.load(wp)); base.eval()
load = lambda c, n: np.load(f"/mnt/project-files/cl-poc/data/quickdraw/{c.replace(' ', '_')}.npy")[:n]
@torch.no_grad()
def read(a, bs=3000):
    out = []
    for i in range(0, len(a), bs):
        x = torch.tensor(a[i:i + bs], dtype=torch.float32).view(-1, 1, 28, 28) / 255.0
        h1 = F.relu(base.c1(x)); p1 = F.max_pool2d(h1, 2); h2 = F.relu(base.c2(p1)); p2 = F.max_pool2d(h2, 2)
        h3 = F.relu(base.c3(p2)); h4 = F.relu(base.c4(h3))
        out.append(torch.cat([h4.mean((2, 3)), h4.amax((2, 3)), h3.mean((2, 3)), h3.amax((2, 3)), h2.mean((2, 3)), h2.amax((2, 3))], 1).clamp_min(0).sqrt())
    return torch.cat(out)
cache = f"/home/user/multi/{tag}.pt"
if os.path.exists(cache): D = torch.load(cache)
else:
    Bz = torch.cat([read(load(c, 1000)) for c in split["base"]])
    mu = Bz.mean(0); U, S, Vt = torch.linalg.svd(Bz - mu, full_matrices=False)
    D = {"mu": mu, "V": Vt.T.contiguous(), "S": S, "feats": {c: read(load(c, 1500)).half() for c in split["tasks"]}}
    torch.save(D, cache)
V = D["V"][:, :dout]; sd = ((D["S"][:dout] ** 2) / (45 * 1000 - 1)).sqrt()
proj = lambda Z: ((Z.float() - D["mu"]) @ V) / sd            # rotated, unit spread on base categories
class SFI(SF.StatFuse):
    def _pw(s, X): return X                                    # already in square-root, rotated space
L = bench.lessons("lookalike"); out = []
for split_ in ("val", "test"):
    Xall = [proj(D["feats"][c]) for c in L.cats]
    Xtr = [x[:1100] for x in Xall] if split_ == "val" else [x[:1200] for x in Xall]
    Xte = [x[1100:1200] for x in Xall] if split_ == "val" else [x[1200:1500] for x in Xall]
    m = SFI(300, dout, r=16, alpha=0.2, w_r=1.0, w_e=1.0); ntr, nte = Xtr[0].shape[0], Xte[0].shape[0]
    for t in range(60):
        lo, hi = 5 * t, 5 * t + 5
        m.learn(torch.cat(Xtr[lo:hi]), torch.arange(lo, hi).repeat_interleave(ntr), t)
        if t + 1 not in (10, 30, 60): continue
        X = torch.cat(Xte[:hi]); Y = torch.arange(hi).repeat_interleave(nte); acc = lambda s: round((s.argmax(1) == Y).float().mean().item() * 100, 2)
        with torch.no_grad():
            m._chol = None; gs = m._gauss(X); ex = m._expert(X); rd = m._ridge(X)
        r = {"split": split_, "dout": dout, "lesson": t + 1, "ridge": acc(rd), "gauss16": acc(gs), "gauss16+experts": acc(0.5 * F.log_softmax(gs, 1) + 2 * ex),
             "numbers_no_ridge": 300 * (dout + 16 * (dout + 1)) + dout * (dout + 1) // 2 + 60 * (dout * 128 + 128 + 645)}
        out.append(r); print(tag, json.dumps(r), flush=True)
json.dump(out, open(f"results/multiread_{tag}_d{dout}.json", "w"), indent=1)
