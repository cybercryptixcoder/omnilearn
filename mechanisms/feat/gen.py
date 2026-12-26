"""Part 2: keep only Gaussians in the 128-number base space, rebuild the closed-form head from them.

Kept per category: mean (128) + count, and depending on the variant
  shared : one pooled within-category covariance (128x128) for everything     -> 300*128 + 8,256 numbers
  full   : a covariance per category (128x128, symmetric 8,256 each)          -> 300*(128+8,256) = 2.5M
  lowr   : per category top-r eigenvectors*sqrt(eig) + diagonal remainder     -> 300*(128 + 128r + 128)
  diag   : per category variance per dimension                                -> 300*256
At a checkpoint the head is rebuilt: draw NS pseudo-drawings per category from its Gaussian, push them
through the same random features phi, form G and S, solve (ridge / LDA). Hyper-parameters picked on
validation rows 1100-1199 using Gaussians fit to rows 0-1099 only.
Also reported: Gaussian classifiers used directly in base space (LDA, QDA with shrink toward pooled).
"""
import sys, json, time, argparse; sys.path.insert(0, "/mnt/project-files/omnilearn-night/mechanisms/feat")
from core import *
ap = argparse.ArgumentParser(); ap.add_argument("--groups", default="lookalike"); ap.add_argument("--D", type=int, default=2048)
ap.add_argument("--kind", default="relu"); ap.add_argument("--scale", type=float, default=1.0); ap.add_argument("--bias", type=float, default=0.5)
ap.add_argument("--variants", default="shared,full,lowr16,diag"); ap.add_argument("--NS", type=int, default=1200)
ap.add_argument("--checks", default="10,30,60"); ap.add_argument("--direct_only", action="store_true")
a = ap.parse_args()
L = lessons(a.groups); phi = FeatMap(a.D, a.kind, a.scale, 0, bias=a.bias); P = L.P; C = L.T * P
checks = tuple(int(x) for x in a.checks.split(","))

def gauss(X):
    mu = X.double().mean(0); Z = X.double() - mu; return mu, Z.T @ Z / (len(X) - 1)
st = {"a": [], "f": []}
for c in range(C):
    st["a"].append(gauss(L.Xtr[c][:VA])); st["f"].append(gauss(L.Xtr[c][:NTR]))

def pooled(which, hi):
    return sum(st[which][c][1] for c in range(hi)) / hi

def direct_scores(X, which, hi, alpha):
    """QDA with each covariance shrunk toward the pooled one by alpha (alpha=1 -> LDA)."""
    Sp = pooled(which, hi); out = torch.zeros(len(X), hi); X = X.double()
    for c in range(hi):
        mu, S = st[which][c]; A = (1 - alpha) * S + alpha * Sp; A = A + 1e-4 * torch.eye(128, dtype=torch.float64)
        Lc = torch.linalg.cholesky(A); Z = torch.linalg.solve_triangular(Lc, (X - mu).T, upper=False)
        out[:, c] = (-0.5 * (Z * Z).sum(0) - torch.log(torch.diagonal(Lc)).sum()).float()
    return out

def sampler(which, hi, variant, gen):
    Sp = pooled(which, hi) + 1e-4 * torch.eye(128, dtype=torch.float64); Lp = torch.linalg.cholesky(Sp)
    def draw(c):
        mu, S = st[which][c]; E = torch.randn(a.NS, 128, generator=gen, dtype=torch.float64)
        if variant == "shared": X = mu + E @ Lp.T
        elif variant == "full": X = mu + E @ torch.linalg.cholesky(S + 1e-4 * torch.eye(128, dtype=torch.float64)).T
        elif variant == "diag": X = mu + E * S.diagonal().sqrt()
        elif variant.startswith("lowr"):
            r = int(variant[4:]); ev, V = torch.linalg.eigh(S); ev, V = ev.flip(0)[:r], V.flip(1)[:, :r]
            rest = (S.diagonal() - (V * V * ev).sum(1)).clamp(min=1e-6)
            E2 = torch.randn(a.NS, r, generator=gen, dtype=torch.float64)
            X = mu + (E2 * ev.sqrt()) @ V.T + E * rest.sqrt()
        return X.float()
    return draw

res = {"args": vars(a), "steps": []}
for T in checks:
    hi = T * P; t = T - 1; Xv, Yv, Xt, Yt = val_test(L, t); rec = {"task": T}
    # direct Gaussian classifiers in base space
    best = None
    for al in (0.0, 0.1, 0.3, 0.6, 1.0):
        v = metrics(direct_scores(Xv, "a", hi, al), Yv)["acc"]; rec[f"qda_val_a{al:g}"] = round(v, 4)
        if best is None or v > best[1]: best = (al, v)
    rec["qda"] = metrics(direct_scores(Xt, "f", hi, best[0]), Yt); rec["qda_alpha"] = best[0]
    rec["lda_base"] = metrics(direct_scores(Xt, "f", hi, 1.0), Yt)
    print(json.dumps(rec), flush=True)
    if not a.direct_only:
        for var in a.variants.split(","):
            t0 = time.time(); acc = Acc(phi.D, C); acc.sep = True
            for which, part in (("a", "a"), ("f", "b")):
                draw = sampler(which, hi, var, torch.Generator().manual_seed(7))
                for c in range(hi): acc.add(phi(draw(c)), torch.full((a.NS,), c), part)
            r2 = {}
            for name, grid in (("ridge", LAMS), ("lda", SHS)):
                bv = None
                for h in grid:
                    try:
                        W, b = (solve_ridge(acc.Ga, acc.Sa[:, :hi], h), None) if name == "ridge" else solve_lda(acc.Ga, acc.Sa[:, :hi], acc.na[:hi], h)
                    except Exception: continue
                    v = metrics(scores(phi, Xv, W, b), Yv)["acc"]
                    if bv is None or v > bv[1]: bv = (h, v)
                W, b = (solve_ridge(acc.Gb, acc.Sb[:, :hi], bv[0]), None) if name == "ridge" else solve_lda(acc.Gb, acc.Sb[:, :hi], acc.nb[:hi], bv[0])
                r2[name] = metrics(scores(phi, Xt, W, b), Yt); r2[name + "_hp"] = bv[0]; r2[name + "_val"] = round(bv[1], 4)
            r2["build_s"] = round(time.time() - t0, 1); rec["gen_" + var] = r2
            print(var, json.dumps(r2), flush=True)
            del acc
    res["steps"].append(rec)
os.makedirs(os.path.join(OUT, "results"), exist_ok=True)
json.dump(res, open(os.path.join(OUT, "results", f"gen_{a.groups}_{a.kind}_D{a.D}_NS{a.NS}{'_direct' if a.direct_only else ''}.json"), "w"), indent=1)
