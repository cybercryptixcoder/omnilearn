"""Memory vs accuracy frontier for statistics-only heads. Usage: python3 exp5.py lookalike 0 10,30,60"""
import sys, json, time
from lib import *
kind, seed = sys.argv[1], int(sys.argv[2]); CHECK = [int(x) for x in sys.argv[3].split(",")]; T = max(CHECK)
FM = torch.load(f"{D}/data/feats_multi.pt")
sets = {"v1": lambda c: feat(c), "multi": lambda c: FM[c].float()}
cfg = {"v1": [1024, 2048, 4096], "multi": [1024, 2048, 4096]}
groups = lessons(kind, seed)[:T]; cats = [c for g in groups for c in g]
st = {}
for fs, f in sets.items():
    dim = f(cats[0]).shape[1]
    st[fs] = {"G": Gauss(dim), "R": {d: Ridge(dim, d, seed) for d in cfg[fs]}, "f": f, "dim": dim}
for t in range(T):
    for c in cats[t * P:(t + 1) * P]:
        for fs, s in st.items():
            X = s["f"](c)[:NTR]; s["G"].add(X)
            for r in s["R"].values(): r.add(X)
    if t + 1 not in CHECK: continue
    hi = (t + 1) * P; Y = torch.arange(hi).repeat_interleave(NTE); Gt = Y // P
    rec = {"kind": kind, "lesson": t + 1}
    for fs, s in st.items():
        X = torch.cat([s["f"](c)[NTR:NTR + NTE] for c in cats[:hi]]); dim = s["dim"]
        for sh in (0.001, 0.01, 0.05):
            S = lda(s["G"], X, sh); rec[f"{fs}_lda{sh}_cat"] = acc(S.argmax(1), Y)
            rec[f"{fs}_lda{sh}_router"] = acc(group_scores(S.log_softmax(1)).argmax(1), Gt)
        rec[f"{fs}_lda_mem"] = dim * dim + dim * hi
        S = ncm(s["G"], X); rec[f"{fs}_ncm_cat"] = acc(S.argmax(1), Y)
        for d, r in s["R"].items():
            r.solve(1.0); S = r.score(X)
            rec[f"{fs}_r{d}_cat"] = acc(S.argmax(1), Y); rec[f"{fs}_r{d}_router"] = acc(group_scores((S / 0.05).log_softmax(1)).argmax(1), Gt)
            rec[f"{fs}_r{d}_mem"] = d * d + d * hi
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
