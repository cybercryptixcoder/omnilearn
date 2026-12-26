"""Shared closed-form machinery for the feat/ experiments (1 CPU thread).

A head is defined by a fixed feature map phi (drawn once, before any lesson). The learner keeps only
  G  = sum phi phi^T          (D x D)
  S  = sum phi per category   (D x C)    (== Q = sum phi y^T for one-hot y)
  n  = count per category
For tuning without touching test rows we keep these sums separately for training rows 0-1099 ("a")
and 1100-1199 ("b"): model_a is scored on the b rows (validation); the reported model uses a+b
(all 1200 training rows), scored on the test rows 1200-1499.
"""
import sys, os, time, json, math
sys.path.insert(0, "/mnt/project-files/omnilearn-night/mechanisms")
os.environ["THREADS"] = "1"
import torch
torch.set_num_threads(1)
from bench import lessons, NTR, NTE
VA = 1100   # rows < VA: tuning-train ; VA..1199: validation
OUT = os.path.dirname(os.path.abspath(__file__))

class FeatMap:
    """phi(x) = [x, 1, f(x R + b)]; kind relu | rff | relu+rff"""
    def __init__(self, D, kind="relu", scale=1.0, seed=0, d0=128, bias=0.5):
        g = torch.Generator().manual_seed(1000 + seed)
        self.kind, self.D = kind, D
        Dr = D - d0 - 1; self.Dr = Dr
        if kind == "relu":
            self.R = torch.randn(d0, Dr, generator=g) * (scale / d0 ** 0.5)
            self.b = torch.randn(Dr, generator=g) * bias * scale
        elif kind == "rff":   # k(x,x') = exp(-scale^2 |x-x'|^2 / (2 d0))
            self.R = torch.randn(d0, Dr, generator=g) * (scale / d0 ** 0.5)
            self.b = torch.rand(Dr, generator=g) * 2 * math.pi
        elif kind == "relurff":
            h = Dr // 2
            self.R = torch.cat([torch.randn(d0, h, generator=g) * (1 / d0 ** 0.5), torch.randn(d0, Dr - h, generator=g) * (scale / d0 ** 0.5)], 1)
            self.b = torch.cat([torch.randn(h, generator=g) * 0.5, torch.rand(Dr - h, generator=g) * 2 * math.pi]); self.h = h
    def __call__(self, X):
        X = X.float(); Z = X @ self.R + self.b
        if self.kind == "relu": F = torch.relu(Z)
        elif self.kind == "rff": F = torch.cos(Z) * (2.0 ** 0.5) * 3.0   # x3 so its scale is comparable to x
        else: F = torch.cat([torch.relu(Z[:, :self.h]), torch.cos(Z[:, self.h:]) * (2.0 ** 0.5) * 3.0], 1)
        return torch.cat([X, torch.ones(len(X), 1), F], 1)

class Acc:
    def __init__(self, D, C):
        self.Ga = torch.zeros(D, D, dtype=torch.float64); self.Gb = torch.zeros(D, D, dtype=torch.float64)
        self.Sa = torch.zeros(D, C, dtype=torch.float64); self.Sb = torch.zeros(D, C, dtype=torch.float64)
        self.na = torch.zeros(C, dtype=torch.float64); self.nb = torch.zeros(C, dtype=torch.float64)
    def add(self, H, y, part):
        G, S, n = (self.Ga, self.Sa, self.na) if part == "a" else (self.Gb, self.Sb, self.nb)
        G += (H.T @ H).double()
        for c in y.unique().tolist():
            m = y == c; S[:, c] += H[m].sum(0).double(); n[c] += m.sum()
    sep = False
    def stats(self, which, hi):
        if which == "a": return self.Ga, self.Sa[:, :hi], self.na[:hi]
        if self.sep: return self.Gb, self.Sb[:, :hi], self.nb[:hi]
        return self.Ga + self.Gb, (self.Sa + self.Sb)[:, :hi], (self.na + self.nb)[:hi]

def solve_ridge(G, S, lam):
    D = G.shape[0]; A = G.clone(); A.diagonal().add_(lam * G.diagonal().mean())   # lam relative to mean diag
    return torch.cholesky_solve(S, torch.linalg.cholesky(A))

def solve_lda(G, S, n, sh):
    mu = S / n; N = n.sum(); D = G.shape[0]
    Sw = (G - (S / n) @ S.T) / N
    A = (1 - sh) * Sw; A.diagonal().add_(sh * torch.trace(Sw) / D)
    P = torch.cholesky_solve(mu, torch.linalg.cholesky(A))
    return P, -0.5 * (mu * P).sum(0)

def scores(phi, X, W, b=None, bs=4096):
    out = []
    for i in range(0, len(X), bs):
        s = phi(X[i:i + bs]).double() @ W
        if b is not None: s = s + b
        out.append(s.float())
    return torch.cat(out)

def metrics(sc, Y, P=5):
    pr = sc.argmax(1); g = Y // P
    within = sc.view(len(sc), -1, P)[torch.arange(len(sc)), g].argmax(1)
    return {"acc": (pr == Y).float().mean().item(), "lesson_right": ((pr // P) == g).float().mean().item(),
            "within_lesson": (within == Y % P).float().mean().item()}

def val_test(L, t):
    hi = (t + 1) * L.P
    Xv = torch.cat([L.Xtr[c][VA:NTR] for c in range(hi)]); Yv = torch.arange(hi).repeat_interleave(NTR - VA)
    Xt = torch.cat(L.Xte[:hi]); Yt = torch.arange(hi).repeat_interleave(NTE)
    return Xv, Yv, Xt, Yt

LAMS = (1e-6, 1e-5, 1e-4, 1e-3)   # relative to mean diagonal of G / N-ish scale (see solve_ridge)
SHS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)

def run(L, phi, D, checks=(10, 30, 60), lams=LAMS, shs=SHS, feed=None, tag="", verbose=True):
    """Accumulate lesson by lesson; at checkpoints pick lam / shrink on validation, report test."""
    C = L.T * L.P; acc = Acc(D, C); res = {"tag": tag, "D": D, "steps": []}
    for t in range(max(checks)):
        t0 = time.time()
        for c in range(t * L.P, (t + 1) * L.P):
            if feed is None:
                Xc = L.Xtr[c]; acc.add(phi(Xc[:VA]), torch.full((VA,), c), "a"); acc.add(phi(Xc[VA:]), torch.full((NTR - VA,), c), "b")
            else:
                Xa, Xb = feed(c); acc.add(phi(Xa), torch.full((len(Xa),), c), "a"); acc.add(phi(Xb), torch.full((len(Xb),), c), "b")
        upd = time.time() - t0
        if t + 1 in checks:
            hi = (t + 1) * L.P; Xv, Yv, Xt, Yt = val_test(L, t); rec = {"task": t + 1, "update_s": round(upd, 2)}
            Ga, Sa, na = acc.stats("a", hi); Gf, Sf, nf = acc.stats("f", hi)
            for name, grid in (("ridge", lams), ("lda", shs)):
                if not grid: continue
                best = None
                for h in grid:
                    try:
                        if name == "ridge": W, b = solve_ridge(Ga, Sa, h), None
                        else: W, b = solve_lda(Ga, Sa, na, h)
                    except Exception as e:
                        continue
                    v = metrics(scores(phi, Xv, W, b), Yv)["acc"]; rec[f"{name}_val_{h:g}"] = round(v, 4)
                    if best is None or v > best[1]: best = (h, v)
                h = best[0]
                if name == "ridge": W, b = solve_ridge(Gf, Sf, h), None
                else: W, b = solve_lda(Gf, Sf, nf, h)
                m = metrics(scores(phi, Xt, W, b), Yt); rec[name] = m; rec[name + "_hp"] = h
            res["steps"].append(rec)
            if verbose: print(tag, json.dumps(rec), flush=True)
    return res
