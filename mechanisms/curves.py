"""Lesson-by-lesson curves on the TEST rows (train 0-1199, test 1200-1499), every 5 lessons, for one seed and grouping.
Methods (all from one statfuse learner, plus two reference networks):
  ridge          closed-form head alone (= the integrator's reference statistics head), zero drawings
  gauss          one Gaussian per category, square-root space, full covariance (8,384 numbers per category)
  gauss16        same, compact: 16 strongest directions per category (2,192 numbers per category)
  gauss16+experts  compact Gaussians fused with one frozen expert per lesson   <- proposed default
  fused          ridge + full Gaussians + experts
  big            one MLP retrained from scratch on ALL training drawings so far (breaks the rules; old ceiling)
  saved_only     one MLP trained on the 20 saved drawings per category only
Settings fixed in advance from validation rows (tune_statfuse.py, seed 0 lookalike).
Usage: THREADS=2 python3 curves.py lookalike 0"""
import sys, json, time, torch, torch.nn as nn, torch.nn.functional as F
from bench import lessons
import statfuse as SF
kind, seed = sys.argv[1], int(sys.argv[2]); L = lessons(kind, seed=seed); P = 5
AT = [1] + list(range(5, 61, 5))
torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
m = SF.StatFuse(300, 128, r=0, w_r=1.0, w_e=1.0, seed=seed)
def mlp(o): return nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, o))
def train(X, Y, o, steps):
    net = mlp(o); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(steps):
        b = torch.randint(len(X), (256,), generator=g); loss = F.cross_entropy(net(X[b]), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()
savedX, savedY, out = [], [], []
for t in range(60):
    lo, hi = t * P, (t + 1) * P
    X = torch.cat(L.Xtr[lo:hi]); Y = torch.arange(lo, hi).repeat_interleave(1200)
    t0 = time.time(); m.learn(X, Y, t); dt = time.time() - t0
    for c in range(lo, hi):
        ix = torch.randperm(1200, generator=g)[:20]; savedX.append(L.Xtr[c][ix]); savedY += [c] * 20
    if t + 1 not in AT: continue
    Xt = torch.cat(L.Xte[:hi]); Yt = torch.arange(hi).repeat_interleave(300)
    acc = lambda sc: round((sc.argmax(1) == Yt).float().mean().item() * 100, 2)
    rec = {"lesson": t + 1, "learn_s": round(dt, 2)}
    with torch.no_grad():
        ridge = m._ridge(Xt); expert = m._expert(Xt)
        m.alpha = 0.2; m._chol = None; gfull = m._gauss(Xt)
        full = dict(m.cov)
        for c in range(m.seen):
            ev, V = torch.linalg.eigh(full[c]); m.cov[c] = (V[:, -16:].clone(), ev[-16:].clamp_min(0).clone())
        m.r = 16; m._chol = None; g16 = m._gauss(Xt); m.cov = full; m.r = 0; m._chol = None
        rec["ridge"] = acc(ridge); rec["gauss"] = acc(gfull); rec["gauss16"] = acc(g16)
        rec["gauss16+experts"] = acc(0.5 * F.log_softmax(g16, 1) + 2 * expert)
        rec["gauss+experts"] = acc(0.5 * F.log_softmax(gfull, 1) + 2 * expert)
        rec["fused"] = acc(F.log_softmax(16 * ridge, 1) + 0.5 * F.log_softmax(gfull, 1) + 2 * expert)
        rec["lesson_right_gauss16+experts"] = round(((0.5 * F.log_softmax(g16, 1) + 2 * expert).argmax(1) // P == Yt // P).float().mean().item() * 100, 2)
    Xa = torch.cat(L.Xtr[:hi]); Ya = torch.arange(hi).repeat_interleave(1200)
    nb = train(Xa, Ya, hi, 3000); ns = train(torch.cat(savedX), torch.tensor(savedY), hi, 400)
    with torch.no_grad(): rec["big"] = acc(nb(Xt)); rec["saved_only"] = acc(ns(Xt))
    out.append(rec); print(json.dumps(rec), flush=True)
json.dump({"kind": kind, "seed": seed, "steps": out}, open(f"results/curves_{kind}_s{seed}.json", "w"), indent=1)
