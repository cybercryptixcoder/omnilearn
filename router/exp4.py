"""Augmented teaching + test-time mirror averaging, statistics-only ridge head.
Usage: python3 exp4.py lookalike 0 10,30,60 4096,6144"""
import sys, json, time
from lib import *
kind, seed = sys.argv[1], int(sys.argv[2]); CHECK = [int(x) for x in sys.argv[3].split(",")]
Ds = [int(x) for x in sys.argv[4].split(",")]; T = max(CHECK)
A = torch.load(f"{D}/data/aug_multi.pt")
groups = lessons(kind, seed)[:T]; cats = [c for g in groups for c in g]
dim = 640
rs = {}
for d in Ds:
    rs[(d, "orig")] = Ridge(dim, d, seed); rs[(d, "aug")] = Ridge(dim, d, seed)
for t in range(T):
    lo, hi = t * P, (t + 1) * P
    for c in cats[lo:hi]:
        tr = A[c]["tr"].float()
        for d in Ds:
            rs[(d, "orig")].add(tr[:, 0]); rs[(d, "aug")].add(tr.reshape(-1, dim))
    if t + 1 not in CHECK: continue
    t0 = time.time()
    te = torch.cat([A[c]["te"].float() for c in cats[:hi]])         # N,2,640
    Y = torch.arange(hi).repeat_interleave(NTE); Gt = Y // P
    rec = {"kind": kind, "lesson": t + 1}
    for (d, how), r in rs.items():
        r.solve(1.0)
        s0 = r.score(te[:, 0]); s1 = r.score(te[:, 1]); s2 = (s0 + s1) / 2
        for tag, s in (("", s0), ("_tta", s2)):
            rec[f"r{d}_{how}{tag}_cat"] = acc(s.argmax(1), Y)
            rec[f"r{d}_{how}{tag}_router"] = acc(group_scores((s / 0.05).log_softmax(1)).argmax(1), Gt)
    rec["eval_s"] = round(time.time() - t0, 1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
