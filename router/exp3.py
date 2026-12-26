"""Ridge router/classifier on richer read-outs of the frozen base. Usage: python3 exp3.py lookalike 0 10,30,60 multi"""
import sys, json, time
from lib import *
kind, seed = sys.argv[1], int(sys.argv[2]); CHECK = [int(x) for x in sys.argv[3].split(",")]; fname = sys.argv[4]
Ds = [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "2048,6144").split(",")]
T = max(CHECK); torch.manual_seed(seed)
FX = torch.load(f"{D}/data/feats_{fname}.pt")
groups, cats, Xtr, Xte = data(kind, seed, T, f=lambda c: FX[c])  # kept half; cast when used
dim = Xtr[0].shape[1]
rs = {d: Ridge(dim, d, seed) for d in Ds if d > 0}
if 0 in Ds:  # plain linear ridge on the read-out itself (no random features)
    rl = Ridge(dim, dim, seed, act="lin"); rl.P = torch.eye(dim); rs[0] = rl
G = Gauss(dim) if dim <= 1200 else None
for t in range(T):
    lo, hi = t * P, (t + 1) * P
    for c in range(lo, hi):
        for r in rs.values(): r.add(Xtr[c].float())
        if G is not None: G.add(Xtr[c].float())
    if t + 1 not in CHECK: continue
    t0 = time.time(); X = torch.cat(Xte[:hi]).float(); Y = torch.arange(hi).repeat_interleave(NTE); Gt = Y // P
    rec = {"kind": kind, "feats": fname, "dim": dim, "lesson": t + 1}
    for d, r in rs.items():
        for lam in (1.0,):
            r.solve(lam); s = r.score(X)
            rec[f"r{d}_l{lam:g}_cat"] = acc(s.argmax(1), Y); rec[f"r{d}_l{lam:g}_router"] = acc(group_scores((s / 0.05).log_softmax(1)).argmax(1), Gt)
    if G is not None:
        for sh in (0.01, 0.1): rec[f"lda{sh}_cat"] = acc(lda(G, X, sh).argmax(1), Y)
    rec["eval_s"] = round(time.time() - t0, 1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
