"""Equal-memory comparison: one Gaussian with 16 strong directions per category vs a mixture of 2 with 8 directions
each, or 4 with 4 each (all ~2.2k numbers per category). Square-root space, pooled spread for the rest, 20% shrink.
Validation rows, seed 0 lookalike, lessons 30 and 60. Usage: THREADS=1 python3 mixq.py"""
import json, torch, gens as GN
from bench import lessons
L = lessons("lookalike"); P = 5
Xtr = [GN.fwd(x[:1100], 0.5) for x in L.Xtr]; Xva = [GN.fwd(x[1100:1200], 0.5) for x in L.Xtr]
g = torch.Generator().manual_seed(0)
poolS = torch.zeros(128, 128); pn = 0
for x in Xtr: poolS += torch.cov(x.T) * (len(x) - 1); pn += len(x) - 1
def kmeans(X, k, it=15):
    cen = X[torch.randperm(len(X), generator=g)[:k]].clone()
    for _ in range(it):
        a = torch.cdist(X, cen).argmin(1); cen = torch.stack([X[a == j].mean(0) if (a == j).sum() > 10 else cen[j] for j in range(k)])
    return a
def comps(X, k, r):
    a = kmeans(X, k) if k > 1 else torch.zeros(len(X), dtype=torch.long); out = []
    for j in range(k):
        Z = X[a == j]
        if len(Z) < 20: continue
        C = torch.cov(Z.T); ev, V = torch.linalg.eigh(C); out.append((len(Z) / len(X), Z.mean(0), V[:, -r:], ev[-r:].clamp_min(0)))
    return out
res = {}
for T in (30, 60):
    hi = T * P; Sh = poolS / pn  # pooled over all 300 here only for speed: equal for every variant
    Xv = torch.cat(Xva[:hi]); Yv = torch.arange(hi).repeat_interleave(100)
    for k, r in ((1, 16), (2, 8), (4, 4), (2, 16), (1, 32)):
        sc = torch.empty(len(Xv), hi)
        for c in range(hi):
            lls = []
            for w, mu, V, ev in comps(Xtr[c], k, r):
                Pp = torch.eye(128) - V @ V.T; C = V @ torch.diag(ev) @ V.T + Pp @ Sh @ Pp; C = 0.8 * C + 0.2 * Sh + 1e-5 * torch.eye(128)
                Lc = torch.linalg.cholesky(C); d = torch.linalg.solve_triangular(Lc, (Xv - mu).T, upper=False)
                lls.append(torch.log(torch.tensor(w)) - 0.5 * (d * d).sum(0) - torch.log(Lc.diagonal()).sum())
            sc[:, c] = torch.logsumexp(torch.stack(lls), 0)
        key = f"T{T}_k{k}_r{r}"; res[key] = {"acc": round((sc.argmax(1) == Yv).float().mean().item() * 100, 2), "numbers_per_cat": k * (128 + r * 129)}
        print(key, res[key], flush=True)
json.dump(res, open("results/mixq_val.json", "w"), indent=1)
