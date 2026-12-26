"""Score fixed statfuse settings on another base's features. Usage: THREADS=1 SF_NORM_PATH=norm.pt python3 feats_check.py feats.pt tag [val|test]"""
import sys, json, torch, torch.nn.functional as F
import bench
fp, tag, split = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "val")
C = {k: v.float() for k, v in torch.load(fp).items()}
bench._C = None
import statfuse as SF
L = bench.lessons("lookalike")  # groups built on v1 features (same lessons as everyone)
Xall = [C[c] for c in L.cats]
if split == "val": Xtr = [x[:1100] for x in Xall]; Xte = [x[1100:1200] for x in Xall]
else: Xtr = [x[:1200] for x in Xall]; Xte = [x[1200:1500] for x in Xall]
ntr, nte = Xtr[0].shape[0], Xte[0].shape[0]
m = SF.StatFuse(300, Xtr[0].shape[1], r=0, w_r=1.0, w_e=1.0); out = []
for t in range(60):
    lo, hi = t * 5, t * 5 + 5
    m.learn(torch.cat(Xtr[lo:hi]), torch.arange(lo, hi).repeat_interleave(ntr), t)
    if t + 1 not in (10, 30, 60): continue
    X = torch.cat(Xte[:hi]); Y = torch.arange(hi).repeat_interleave(nte); acc = lambda s: round((s.argmax(1) == Y).float().mean().item() * 100, 2)
    with torch.no_grad():
        ridge = m._ridge(X); ex = m._expert(X); m.alpha = 0.2; m._chol = None; gf = m._gauss(X)
        full = dict(m.cov)
        for c in range(m.seen):
            ev, V = torch.linalg.eigh(full[c]); m.cov[c] = (V[:, -16:].clone(), ev[-16:].clamp_min(0).clone())
        m.r = 16; m._chol = None; g16 = m._gauss(X); m.cov = full; m.r = 0; m._chol = None
    r = {"lesson": t + 1, "ridge": acc(ridge), "gauss": acc(gf), "gauss16": acc(g16), "gauss16+experts": acc(0.5 * F.log_softmax(g16, 1) + 2 * ex),
         "fused": acc(F.log_softmax(16 * ridge, 1) + 0.5 * F.log_softmax(gf, 1) + 2 * ex)}
    out.append(r); print(tag, split, json.dumps(r), flush=True)
json.dump(out, open(f"results/feats_{tag}_{split}.json", "w"), indent=1)
