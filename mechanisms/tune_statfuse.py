"""Tune statfuse on VALIDATION rows only (train rows 0-1099, score rows 1100-1199). Seed 0, both groupings.
Usage: THREADS=4 python3 tune_statfuse.py lookalike"""
import sys, json, itertools, torch
from bench import lessons
import statfuse as SF
kind = sys.argv[1]; L = lessons(kind); P = 5; AT = (10, 30, 60)
Xtr = [x[:1100] for x in L.Xtr]; Xva = [x[1100:1200] for x in L.Xtr]
m = SF.StatFuse(300, 128, r=0, w_r=1.0, w_e=1.0)
res = []
for t in range(60):
    lo, hi = t * P, (t + 1) * P
    m.learn(torch.cat(Xtr[lo:hi]), torch.arange(lo, hi).repeat_interleave(1100), t)
    if t + 1 not in AT: continue
    X = torch.cat(Xva[:hi]); Y = torch.arange(hi).repeat_interleave(100)
    ridge = m._ridge(X); expert = m._expert(X)
    acc = lambda sc: round((sc.argmax(1) == Y).float().mean().item() * 100, 2)
    full = {k: v for k, v in m.cov.items()}
    for r in (0, 4, 8, 16):
        if r: 
            for c in range(m.seen):
                ev, V = torch.linalg.eigh(full[c]); m.cov[c] = (V[:, -r:].clone(), ev[-r:].clamp_min(0).clone())
        else: m.cov = dict(full)
        m.r = r
        for alpha in (0.2, 0.45, 0.7):
            m.alpha = alpha; m._chol = None; gauss = m._gauss(X)
            comp = {"ridge": ridge, "gauss": gauss, "expert": expert}
            for tau, wr, wg, we in itertools.product((8, 16, 32, 64), (0, 0.5, 1), (0, 0.5, 1), (0, 0.5, 1, 2)):
                if wr == 0 and wg == 0: continue
                if wr == 0 and tau != 8: continue
                res.append({"lesson": t + 1, "r": r, "alpha": alpha, "tau": tau, "w_r": wr, "w_g": wg, "w_e": we,
                            "acc": acc(m.fuse(comp, tau, wr, wg, we))})
    m.cov = full; m.r = 0; m._chol = None
    best = max([x for x in res if x["lesson"] == t + 1], key=lambda x: x["acc"])
    print(t + 1, "ridge", acc(ridge), "best", best, flush=True)
json.dump(res, open(f"results/tune_statfuse_{kind}.json", "w"))
