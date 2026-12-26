"""Gaussian per category in the 128-number base space (no random features, no saved drawings).

Kept per category: mean (128) + covariance (128x128 symmetric = 8,256) + count. Pooled covariance = running
average of those (fixed size). Score of category c: log N(x; mu_c, S_c(alpha, gamma)) with
S_c = (1-alpha) * S_c + alpha * S_pooled  + gamma * (trace/128) I.
Optional: power transform of the raw (non-negative) base outputs, x -> x^0.75, standardised with lesson 1's stats;
optional mixture: K Gaussians per category (k-means inside the lesson's drawings, each component's covariance shrunk
toward its category's). alpha, gamma, transform picked on validation rows 1100-1199 (fit to rows 0-1099).
"""
import sys, json, time, argparse; sys.path.insert(0, "/mnt/project-files/omnilearn-night/mechanisms/feat")
from core import *
ap = argparse.ArgumentParser(); ap.add_argument("--groups", default="lookalike"); ap.add_argument("--checks", default="10,30,60")
ap.add_argument("--K", type=int, default=1); ap.add_argument("--power", type=float, default=1.0)
a = ap.parse_args()
L = lessons(a.groups); P = L.P; C = L.T * P; checks = tuple(int(x) for x in a.checks.split(","))
norm = torch.load("/home/user/cl/feat_norm.pt")
if a.power != 1.0:
    raw = lambda X: (X * norm["std"] + norm["mean"]).clamp(min=0) ** a.power
    Z1 = torch.cat([raw(x[:NTR]) for x in L.Xtr[:P]]); m1, s1 = Z1.mean(0), Z1.std(0) + 1e-6   # lesson 1 only
    tf = lambda X: (raw(X) - m1) / s1
    L.Xtr = [tf(x) for x in L.Xtr]; L.Xte = [tf(x) for x in L.Xte]
I = torch.eye(128, dtype=torch.float64)
def fitc(X, K, gen):
    X = X.double(); mu = X.mean(0); S = (X - mu).T @ (X - mu) / (len(X) - 1)
    comps = [(1.0, mu, S)]
    if K > 1:
        cen = X[torch.randperm(len(X), generator=gen)[:K]]
        for _ in range(10):
            asg = torch.cdist(X, cen).argmin(1); cen = torch.stack([X[asg == k].mean(0) if (asg == k).sum() > 5 else cen[k] for k in range(K)])
        comps = []
        for k in range(K):
            Xk = X[asg == k]
            if len(Xk) < 20: continue
            mk = Xk.mean(0); Sk = (Xk - mk).T @ (Xk - mk) / (len(Xk) - 1)
            comps.append((len(Xk) / len(X), mk, 0.5 * Sk + 0.5 * S))
    return mu, S, comps
gen = torch.Generator().manual_seed(0)
st = {w: [fitc(L.Xtr[c][:VA] if w == "a" else L.Xtr[c][:NTR], a.K, gen) for c in range(C)] for w in ("a", "f")}
def score(X, w, hi, al, ga):
    Sp = sum(st[w][c][1] for c in range(hi)) / hi; X = X.double(); out = torch.zeros(len(X), hi)
    for c in range(hi):
        parts = []
        for pi, mu, S in st[w][c][2]:
            A = (1 - al) * S + al * Sp; A = A + (ga * torch.trace(A) / 128 + 1e-6) * I
            Lc = torch.linalg.cholesky(A); Z = torch.linalg.solve_triangular(Lc, (X - mu).T, upper=False)
            parts.append(math.log(pi) - 0.5 * (Z * Z).sum(0) - torch.log(torch.diagonal(Lc)).sum())
        out[:, c] = torch.logsumexp(torch.stack(parts), 0).float()
    return out
res = {"args": vars(a), "numbers_kept_per_category": 128 * a.K + 8256 * a.K + a.K, "steps": []}
for T in checks:
    t0 = time.time(); hi = T * P; Xv, Yv, Xt, Yt = val_test(L, T - 1); rec = {"task": T}; best = None
    for al in (0.3, 0.45, 0.6, 0.75):
        for ga in (0.0, 0.01):
            v = metrics(score(Xv, "a", hi, al, ga), Yv)["acc"]; rec[f"val_a{al:g}_g{ga:g}"] = round(v, 4)
            if best is None or v > best[0]: best = (v, al, ga)
    rec["alpha"], rec["gamma"] = best[1], best[2]; rec["test"] = metrics(score(Xt, "f", hi, best[1], best[2]), Yt)
    rec["s"] = round(time.time() - t0, 1); res["steps"].append(rec); print(json.dumps(rec), flush=True)
json.dump(res, open(os.path.join(OUT, "results", f"qda_{a.groups}_K{a.K}_p{a.power:g}.json"), "w"), indent=1)
