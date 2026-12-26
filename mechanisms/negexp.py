"""Experts that know their own territory without stored drawings: each lesson's expert gets a "not one of mine"
output, trained against pseudo-drawings sampled from the compact Gaussians of older categories (fixed 3,000 per
lesson, so cost stays flat). Fused like statfuse. Validation rows, seed 0. Usage: THREADS=1 python3 negexp.py lookalike"""
import sys, json, torch, torch.nn as nn, torch.nn.functional as F
from bench import lessons
import statfuse as SF, gens as GN
kind = sys.argv[1]; L = lessons(kind); P = 5; NNEG = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
Xtr = [x[:1100] for x in L.Xtr]; Xva = [x[1100:1200] for x in L.Xtr]
m = SF.StatFuse(300, 128, r=16, w_r=0.0, w_e=1.0, alpha=0.2)
g = torch.Generator().manual_seed(5); experts = []
def sample_old(hi_old, n):
    """pseudo-drawings from the compact Gaussians (sqrt space) of categories < hi_old"""
    Sh = (m.poolS / max(m.pooln, 1)).float(); cs = torch.randint(hi_old, (n,), generator=g); out = torch.empty(n, 128)
    for c in cs.unique().tolist():
        idx = (cs == c).nonzero().flatten(); V, ev = m.cov[c]; Pp = torch.eye(128) - V @ V.T
        C = V @ torch.diag(ev) @ V.T + Pp @ Sh @ Pp; C = 0.8 * C + 0.2 * Sh + 1e-5 * torch.eye(128)
        y = m.mu[c] + torch.randn(len(idx), 128, generator=g) @ torch.linalg.cholesky(C).T
        out[idx] = GN.back(y, 0.5)
    return out
res = []
for t in range(60):
    lo, hi = t * P, t * P + P
    X = torch.cat(Xtr[lo:hi]); Y = torch.arange(lo, hi).repeat_interleave(1100)
    if t > 0: Xn = sample_old(lo, NNEG)
    m.learn(X, Y, t)
    net = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, P + 1))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); yl = Y - lo
    for _ in range(300):
        b = torch.randint(len(X), (192 if t else 256,), generator=g); xb, yb = X[b], yl[b]
        if t: bn = torch.randint(NNEG, (64,), generator=g); xb = torch.cat([xb, Xn[bn]]); yb = torch.cat([yb, torch.full((64,), P)])
        loss = F.cross_entropy(net(xb), yb); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); experts.append(net)
    if t + 1 not in (10, 30, 60): continue
    Xv = torch.cat(Xva[:hi]); Yv = torch.arange(hi).repeat_interleave(100)
    acc = lambda s: round((s.argmax(1) == Yv).float().mean().item() * 100, 2)
    with torch.no_grad():
        m._chol = None; gs = F.log_softmax(m._gauss(Xv), 1); ex = m._expert(Xv)
        ne = torch.full((len(Xv), hi), -30.0)
        for i, net in enumerate(experts): ne[:, i * P:(i + 1) * P] = F.log_softmax(net(Xv), 1)[:, :P]
        r = {"lesson": t + 1, "gauss16": acc(gs), "gauss16+experts": acc(0.5 * gs + 2 * ex)}
        for w in (0.5, 1, 2, 4): r[f"gauss16+negexperts_w{w}"] = acc(0.5 * gs + w * ne)
        r["negexperts_only"] = acc(ne)
    res.append(r); print(json.dumps(r), flush=True)
json.dump(res, open(f"results/negexp_{kind}_val.json", "w"), indent=1)
