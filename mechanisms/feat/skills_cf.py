"""Part 4: closed-form head on proof 3 (four very different skills, 10 categories each, one lesson per skill).
Features: base v1 on the skills images, normalised with feat_norm (as src/skills.py). Zero saved drawings.
Hyper-parameters picked on a validation split = last 10% of each class's training rows; reported model
uses all training rows; scored on the test rows. Compare RESULTS.md proof 3 (k=20): big 86.1, experts+router 80.8.
"""
import sys, json, time, argparse; sys.path.insert(0, "/mnt/project-files/omnilearn-night/mechanisms/feat")
sys.path.insert(0, "/mnt/project-files/cl-poc/src")
from core import *
import numpy as np
from common import load_base, features, WEIGHTS, DATA
ap = argparse.ArgumentParser(); ap.add_argument("--D", default="2048,4096"); ap.add_argument("--kind", default="relu"); ap.add_argument("--scale", type=float, default=1.0); ap.add_argument("--bias", type=float, default=0.0)
a = ap.parse_args()
cache = os.path.join(OUT, "skills_feats.pt")
d = np.load(os.path.join(DATA, "skills", "skills.npz"))
if os.path.exists(cache): Fz = torch.load(cache)
else:
    t0 = time.time(); base = load_base(); norm = torch.load(os.path.join(WEIGHTS, "feat_norm.pt"))
    Fz = (features(base, d["x"]) - norm["mean"]) / norm["std"]; torch.save(Fz, cache); print("features", round(time.time() - t0, 1), flush=True)
y, sk, te = torch.tensor(d["y"]), torch.tensor(d["skill"]), torch.tensor(d["test"]); cls = sk * 10 + y
# validation: last 10% of each class's training rows
val = torch.zeros(len(y), dtype=torch.bool)
for c in range(40):
    ix = torch.where((cls == c) & ~te)[0]; val[ix[int(0.9 * len(ix)):]] = True
res = {"steps": []}
for D in [int(x) for x in a.D.split(",")]:
    phi = FeatMap(D, a.kind, a.scale, 0, bias=a.bias); acc = Acc(D, 40)
    for t in range(4):
        m = (sk == t) & ~te
        for part, mm in (("a", m & ~val), ("b", m & val)): acc.add(phi(Fz[mm]), cls[mm], part)
        hi = (t + 1) * 10; mv = val & (sk <= t); mt = te & (sk <= t); rec = {"D": D, "task": t + 1}
        Ga, Sa, na = acc.stats("a", hi); Gf, Sf, nf = acc.stats("f", hi)
        for name, grid in (("ridge", LAMS + (1e-2, 1e-1)), ("lda", SHS + (1e-1,))):
            best = None
            for h in grid:
                try: W, b = (solve_ridge(Ga, Sa, h), None) if name == "ridge" else solve_lda(Ga, Sa, na, h)
                except Exception: continue
                v = (scores(phi, Fz[mv], W, b).argmax(1) == cls[mv]).float().mean().item()
                if best is None or v > best[1]: best = (h, v)
            W, b = (solve_ridge(Gf, Sf, best[0]), None) if name == "ridge" else solve_lda(Gf, Sf, nf, best[0])
            pr = scores(phi, Fz[mt], W, b).argmax(1); ok = (pr == cls[mt]).float(); g = sk[mt]
            rec[name] = ok.mean().item(); rec[name + "_per_skill"] = [ok[g == s].mean().item() for s in range(t + 1)]
            rec[name + "_skill_right"] = ((pr // 10) == g).float().mean().item(); rec[name + "_hp"] = best[0]
        res["steps"].append(rec); print(json.dumps(rec), flush=True)
# Gaussian per category in base space (QDA, covariance shrunk toward pooled by alpha, picked on validation)
I = torch.eye(128, dtype=torch.float64)
def gst(m):
    out = []
    for c in range(40):
        X = Fz[m & (cls == c)].double(); mu = X.mean(0); out.append((mu, (X - mu).T @ (X - mu) / (len(X) - 1)))
    return out
sa, sf = gst(~te & ~val), gst(~te)
def qscore(X, st, hi, al):
    Sp = sum(st[c][1] for c in range(hi)) / hi; X = X.double(); o = torch.zeros(len(X), hi)
    for c in range(hi):
        A = (1 - al) * st[c][1] + al * Sp + 1e-4 * I; Lc = torch.linalg.cholesky(A)
        Z = torch.linalg.solve_triangular(Lc, (X - st[c][0]).T, upper=False); o[:, c] = (-0.5 * (Z * Z).sum(0) - torch.log(torch.diagonal(Lc)).sum()).float()
    return o
for t in range(4):
    hi = (t + 1) * 10; mv = val & (sk <= t); mt = te & (sk <= t)
    best = max(((al, (qscore(Fz[mv], sa, hi, al).argmax(1) == cls[mv]).float().mean().item()) for al in (0.0, 0.1, 0.3, 0.6, 1.0)), key=lambda z: z[1])
    pr = qscore(Fz[mt], sf, hi, best[0]).argmax(1); ok = (pr == cls[mt]).float(); g = sk[mt]
    rec = {"method": "qda", "task": t + 1, "qda": ok.mean().item(), "qda_per_skill": [ok[g == s].mean().item() for s in range(t + 1)], "alpha": best[0],
           "qda_skill_right": ((pr // 10) == g).float().mean().item()}
    res["steps"].append(rec); print(json.dumps(rec), flush=True)
json.dump(res, open(os.path.join(OUT, "results", f"skills_cf_{a.kind}.json"), "w"), indent=1)
