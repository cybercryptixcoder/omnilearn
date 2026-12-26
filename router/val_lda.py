"""Pick the Gaussian head's shrinkage on VALIDATION rows only (learn rows 0-1099, score rows 1100-1199),
same lessons as bench.py. One pass of running sums, every shrinkage evaluated at lessons 10/30/60.
Usage: python3 val_lda.py lookalike feats_multi2.pt 4096"""
import sys, json
from lib import *
kind, fn, Dm = sys.argv[1], sys.argv[2], int(sys.argv[3]); NL, CHECK = 1100, (10, 30, 60)
FX = torch.load(fn if fn.startswith("/") else f"{D}/data/{fn}")
groups = lessons(kind, 0); cats = [c for g in groups for c in g]; dim = FX[cats[0]].shape[1]
g = torch.Generator().manual_seed(0); Pm = torch.randn(dim, Dm, generator=g) / dim ** 0.5   # same draw as stats_lda (seed 0)
Gm = torch.zeros(Dm, Dm, dtype=torch.float64); C = []
SH = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1); res = {sh: [] for sh in SH}
for t in range(60):
    for c in cats[t * P:(t + 1) * P]:
        H = torch.relu(FX[c][:NL].float() @ Pm).double(); Gm += H.T @ H; C.append(H.sum(0))
    if t + 1 not in CHECK: continue
    hi = (t + 1) * P; Cm = torch.stack(C, 1); Mu = Cm / NL; Sw = (Gm - Mu @ Cm.T) / (NL * hi)
    Ht = torch.relu(torch.cat([FX[c][NL:NTR].float() for c in cats[:hi]]) @ Pm).double(); Y = torch.arange(hi).repeat_interleave(NTR - NL)
    for sh in SH:
        S = Sw + sh * Sw.diagonal().mean() * torch.eye(Dm, dtype=torch.float64)
        A = torch.cholesky_solve(Mu, torch.linalg.cholesky(S)); b = -0.5 * (Mu * A).sum(0)
        res[sh].append(acc((Ht @ A + b).argmax(1), Y))
    print(t + 1, {sh: round(res[sh][-1], 4) for sh in SH}, flush=True)
print("mean over 10/30/60:", {sh: round(sum(v) / len(v), 4) for sh, v in res.items()})
