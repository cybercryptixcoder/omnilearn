"""How faithful is each per-category 'old drawing model'? Build the closed-form random-feature head (M=2048)
with real data for the newest lesson and generator samples for every older category, and compare with the exact
head (60.2% lookalike at lesson 30). Equal-memory comparisons in numbers stored per category.
Usage: THREADS=4 python3 genq.py lookalike 30"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, numpy as np
from bench import lessons, NTR, NTE, DATA
from gens import GENS, raw_of, to_x, reset_shared
kind, TT = sys.argv[1], int(sys.argv[2]); which = sys.argv[3].split(",") if len(sys.argv) > 3 else list(GENS)
L = lessons(kind); P = L.P; hi = TT * P; lo = hi - P
g = torch.Generator().manual_seed(1); M = 2048
Wrp = torch.randn(128, M, generator=g) / 128 ** 0.5
phi = lambda x: torch.relu(x @ Wrp)
Xte = torch.cat(L.Xte[:hi]); Yte = torch.arange(hi).repeat_interleave(NTE); Zt = phi(Xte)
def head(blocks):
    G = torch.zeros(M, M, dtype=torch.float64); S = torch.zeros(hi, M, dtype=torch.float64)
    for c, (Z, w) in enumerate(blocks):
        G += w * (Z.T @ Z).double(); S[c] = w * Z.double().sum(0)
    G.diagonal().add_(30.0); A = torch.cholesky_solve(S.T.contiguous(), torch.linalg.cholesky(G)).float()
    p = (Zt @ A).argmax(1); return round((p == Yte).double().mean().item() * 100, 2)
out = {"kind": kind, "lesson": TT}
out["exact"] = head([(phi(L.Xtr[c]), 1.0) for c in range(hi)])
print("exact", out["exact"], flush=True)
for name in which:
    reset_shared(); t0 = time.time(); fitf, samplef, nums = GENS[name]
    blocks = []
    for c in range(hi):
        if c >= lo: blocks.append((phi(L.Xtr[c]), 1.0)); continue
        st = fitf(L.Xtr[c], g); Xs = samplef(st, 600, g); blocks.append((phi(Xs), NTR / len(Xs)))
    out[name] = {"acc": head(blocks), "numbers_per_cat": nums(st), "s": round(time.time() - t0, 1)}
    print(name, out[name], flush=True)
os.makedirs("results", exist_ok=True)
json.dump(out, open(f"results/genq_{kind}_{TT}_{'-'.join(which) if len(which) < len(GENS) else 'all'}.json", "w"), indent=1)
