"""Growing features + a compact model of old drawings + exact statistics, combined.

Parts (all at the frozen base layer, no drawings kept):
  exact  closed-form ridge head on random ReLU features (M) of the base output; running sums G, S (exact, order-free)
  gen    per-category generator (default: 'spiked' Gaussian on sqrt of the raw base output = mean + r strongest
         spread directions + one pooled spread shared by all categories; 128 + r*129 numbers per category)
  grown  closed-form head on [random features | hidden layer of every lesson's expert (128 each)], rebuilt from
         real drawings of the newest lesson + generator samples of every older category (consistent Gram matrix)
  qda    the same per-category Gaussians used directly as a classifier (who explains this drawing best)
Fused score = sum of the heads' log-probabilities (each head turned into probabilities with a temperature fitted on
the newest lesson's own training drawings, which are available at that moment).

Usage: THREADS=4 python3 grow5.py --groups lookalike --seed 0 --gen spiked8_sqrt --at 10,30,60
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from bench import lessons, NTR, NTE
import gens as GN

ap = argparse.ArgumentParser()
ap.add_argument("--groups", default="lookalike"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--gen", default="spiked8_sqrt"); ap.add_argument("--M", type=int, default=2048)
ap.add_argument("--ns", type=int, default=300); ap.add_argument("--lam", type=float, default=30.)
ap.add_argument("--at", default="10,30,60"); ap.add_argument("--qda_pow", type=float, default=0.5)
ap.add_argument("--qda_alpha", type=float, default=0.45); ap.add_argument("--tag", default="")
ap.add_argument("--val", action="store_true", help="train on rows 0-1099, score on 1100-1199 (for tuning)")
a = ap.parse_args()
AT = [int(x) for x in a.at.split(",")]
L = lessons(a.groups, seed=a.seed); P = L.P; T = max(AT)
if a.val:
    L.Xte = [x[1100:1200] for x in L.Xtr]; L.Xtr = [x[:1100] for x in L.Xtr]
ntr = L.Xtr[0].shape[0]; nte = L.Xte[0].shape[0]
torch.manual_seed(a.seed); g = torch.Generator().manual_seed(100 + a.seed)
Wrp = torch.randn(128, a.M, generator=g) / 128 ** 0.5
fitf, samplef, numsf = GN.GENS[a.gen]; GN.reset_shared()

def mlp(o, h=128): return nn.Sequential(nn.Linear(128, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, o))
def fit(net, X, Y, steps=300, bs=256):
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); net.train()
    for _ in range(steps):
        b = torch.randint(len(X), (bs,)); loss = F.cross_entropy(net(X[b]), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); [q.requires_grad_(False) for q in net.parameters()]; return net
experts = []
def phi(X, nb):
    with torch.no_grad():
        return torch.cat([torch.relu(X @ Wrp)] + [torch.relu(experts[i][0](X)) for i in range(nb)], 1)

# exact running sums for the random-feature block
Gx = torch.zeros(a.M, a.M, dtype=torch.float64); Sx = torch.zeros(T * P, a.M, dtype=torch.float64)
# per-category QDA statistics in power space (mean + covariance; covariance kept only for the qda_full variant)
qmu, qcov, pool_S, pool_n = [], [], torch.zeros(128, 128), 0
states = []

def solve(G, S, lam):
    G = G.clone(); G.diagonal().add_(lam)
    return torch.cholesky_solve(S.T.contiguous(), torch.linalg.cholesky(G)).float()

def scores_chunks(X, fn, bs=4096):
    return torch.cat([fn(X[i:i + bs]) for i in range(0, len(X), bs)])

def temp_fit(sc, y):
    """temperature for softmax(sc * t), fitted on labelled rows (newest lesson's training rows)"""
    best = None
    for t in [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256]:
        nll = F.cross_entropy(sc * t, y).item()
        if best is None or nll < best[0]: best = (nll, t)
    return best[1]

def qda_scores(X, hi):
    Yp = GN.fwd(X, a.qda_pow); Sh = pool_S / max(pool_n, 1)
    out = torch.empty(len(X), hi)
    for c in range(hi):
        C = (1 - a.qda_alpha) * qcov[c] + a.qda_alpha * Sh + 1e-5 * torch.eye(128)
        Lc = torch.linalg.cholesky(C); d = torch.linalg.solve_triangular(Lc, (Yp - qmu[c]).T, upper=False)
        out[:, c] = -0.5 * (d * d).sum(0) - torch.log(Lc.diagonal()).sum()
    return out

log = {"args": vars(a), "steps": []}
for t in range(T):
    lo, hi = t * P, (t + 1) * P
    Xn = torch.cat(L.Xtr[lo:hi]); Yn = torch.arange(P).repeat_interleave(ntr)
    experts.append(fit(mlp(P), Xn, Yn))
    for c in range(lo, hi):
        H = torch.relu(L.Xtr[c] @ Wrp).double(); Gx += H.T @ H; Sx[c] = H.sum(0)
        states.append(fitf(L.Xtr[c], g))
        Yp = GN.fwd(L.Xtr[c], a.qda_pow); qmu.append(Yp.mean(0)); C = torch.cov(Yp.T); qcov.append(C)
        pool_S += C * (len(Yp) - 1); pool_n += len(Yp) - 1
    if (t + 1) not in AT: continue
    t0 = time.time(); rec = {"lesson": t + 1, "gen_numbers_per_cat": numsf(states[0])}
    Xte = torch.cat(L.Xte[:hi]); Yte = torch.arange(hi).repeat_interleave(nte)
    Xcal = Xn; Ycal = torch.arange(lo, hi).repeat_interleave(ntr)    # newest lesson's training rows (for temperatures)
    # build consistent sums for gen (rp block only) and grown
    d = a.M + 128 * (t + 1); G = torch.zeros(d, d, dtype=torch.float64); S = torch.zeros(hi, d, dtype=torch.float64)
    for c in range(hi):
        if c >= lo: Z = phi(L.Xtr[c], t + 1); w = 1.0
        else: Xs = samplef(states[c], a.ns, g); Z = phi(Xs, t + 1); w = ntr / len(Xs)
        G += w * (Z.T @ Z).double(); S[c] = w * Z.double().sum(0)
    heads = {}
    heads["exact"] = (lambda W: (lambda X: torch.relu(X @ Wrp) @ W))(solve(Gx, Sx[:hi], a.lam))
    heads["gen_rp"] = (lambda W: (lambda X: torch.relu(X @ Wrp) @ W))(solve(G[:a.M, :a.M], S[:, :a.M], a.lam))
    heads["grown"] = (lambda W: (lambda X: phi(X, t + 1) @ W))(solve(G, S, a.lam)); del G
    heads["qda"] = lambda X: qda_scores(X, hi)
    sc, cal = {}, {}
    for k, fn in heads.items():
        sc[k] = scores_chunks(Xte, fn); cal[k] = temp_fit(fn(Xcal), Ycal)
        p = sc[k].argmax(1); rec[k] = round((p == Yte).double().mean().item() * 100, 2)
        rec[k + "_lesson_right"] = round((p // P == Yte // P).double().mean().item() * 100, 2)
    lp = {k: F.log_softmax(sc[k] * cal[k], 1) for k in sc}
    for combo in (("exact", "grown"), ("exact", "qda"), ("grown", "qda"), ("exact", "grown", "qda")):
        p = sum(lp[k] for k in combo).argmax(1)
        rec["+".join(combo)] = round((p == Yte).double().mean().item() * 100, 2)
    rec["temps"] = cal; rec["seconds"] = round(time.time() - t0, 1)
    log["steps"].append(rec); print(json.dumps(rec), flush=True)
os.makedirs("results", exist_ok=True)
json.dump(log, open(f"results/grow5_{a.groups}_s{a.seed}_{a.gen}_M{a.M}{'_val' if a.val else ''}{a.tag}.json", "w"), indent=1)
