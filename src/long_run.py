"""Proof 2: many doodle lessons in a row. Each lesson (task) is a group of
several new categories (default 60 lessons x 5 categories = all 300 task categories).

Rules for every method: when a lesson arrives its training drawings are
available; after the update they are thrown away, except `k` saved drawings per
category. Every method sees the same data in the same order and sits on the
same frozen base (128 numbers per drawing). Each update costs a fixed number
of training steps.

Groups (--groups):
  random     categories grouped at random: telling groups apart is as hard as naming the drawing
  lookalike  categories grouped by how alike their drawings look (clustered on base features):
             groups differ from each other, so the router's job is easier and the experts' is harder

Methods
  plain         one network, keeps training on each new lesson's drawings only
  plain_replay  the same network, also practising on the saved drawings (headline comparison)
  saved_only    a network trained from scratch on the saved drawings only
  ours          a new expert per lesson (multi-class within its group, then frozen) +
                a router retrained from scratch on saved drawings to name the GROUP only
  ours_soft     same parts, router probability x expert probability instead of one hard pick
  ours_notmine  experts also learn "not one of mine" (against saved drawings of earlier lessons),
                so a wrong route can fall to the next-best expert
  ours_oracle   experts told the right group: the experts' own accuracy within their groups
  big           one network trained from scratch on ALL drawings so far (breaks the rule; ceiling)

Usage: python3 long_run.py --k 20 --groups random --seed 0
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=20); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--per-task", type=int, default=5); ap.add_argument("--tasks", type=int, default=60)
ap.add_argument("--groups", default="random", choices=["random", "lookalike"]); args = ap.parse_args()
torch.manual_seed(args.seed); rng = np.random.RandomState(args.seed)
NTR, NTE = 1200, 300
STEPS_EXPERT, STEPS_ROUTER, STEPS_PLAIN, STEPS_BIG, BS = 300, 400, 300, 3000, 256
T, P = args.tasks, args.per_task

# ---------- features (cached) ----------
allc = split()["tasks"]
cache = os.path.join(DATA, "task_feats.pt")
if os.path.exists(cache): C = torch.load(cache)
else:
    base = load_base(); C = {c: features(base, load_cat(c, NTR + NTE)) for c in allc}; torch.save(C, cache)
norm = torch.load(os.path.join(WEIGHTS, "feat_norm.pt"))
f = lambda c: (C[c] - norm["mean"]) / norm["std"]

# ---------- build the lessons ----------
pool = [allc[i] for i in rng.permutation(len(allc))][: T * P]
if args.groups == "random":
    groups = [pool[i * P:(i + 1) * P] for i in range(T)]
else:  # greedy: take a category, add its P-1 nearest unassigned neighbours (mean training features)
    M = torch.stack([f(c)[:NTR].mean(0) for c in pool]); M = M / M.norm(dim=1, keepdim=True)
    left, groups = list(range(len(pool))), []
    while left:
        a = left[0]; rest = sorted(left[1:], key=lambda j: -(M[a] @ M[j]).item())[: P - 1]
        g = [a] + rest; groups.append([pool[j] for j in g]); left = [j for j in left if j not in g]
    groups = [groups[i] for i in rng.permutation(len(groups))]
cats = [c for g in groups for c in g]
Xtr = [f(c)[:NTR] for c in cats]; Xte = [f(c)[NTR:NTR + NTE] for c in cats]

def mlp(o, h=256, nin=128): return nn.Sequential(nn.Linear(nin, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, o))
def fit(net, X, Y, steps, mask=None, X2=None, Y2=None):
    """Adam for a fixed number of steps. (X2,Y2), if given, fills half of every batch."""
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); net.train()
    for _ in range(steps):
        if X2 is None: b = torch.randint(len(X), (BS,)); x, y = X[b], Y[b]
        else:
            b1, b2 = torch.randint(len(X), (BS // 2,)), torch.randint(len(X2), (BS // 2,))
            x, y = torch.cat([X[b1], X2[b2]]), torch.cat([Y[b1], Y2[b2]])
        out = net(x)
        if mask is not None: out = out[:, :mask]
        loss = F.cross_entropy(out, y); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net
def freeze(net):
    for q in net.parameters(): q.requires_grad_(False)
    return net

plain, plain_r = mlp(T * P), mlp(T * P)
experts, experts_n, mem_X, mem_Y = [], [], [], []
log = {"k": args.k, "seed": args.seed, "tasks": T, "per_task": P, "groups_kind": args.groups, "groups": groups, "steps": []}
for t in range(T):
    lo, hi = t * P, (t + 1) * P
    Xn = torch.cat(Xtr[lo:hi]); Yn = torch.arange(lo, hi).repeat_interleave(NTR)
    rec = {"task": t + 1}
    t0 = time.time(); fit(plain, Xn, Yn, STEPS_PLAIN, mask=hi); rec["time_plain"] = time.time() - t0
    keep = torch.ones(len(Xn), dtype=torch.bool)           # save k per new category, then the rest is gone
    for j, c in enumerate(range(lo, hi)):
        ix = rng.choice(NTR, args.k, replace=False); keep[j * NTR + ix] = False
        mem_X.append(Xtr[c][ix]); mem_Y += [c] * args.k
    MX, MY = torch.cat(mem_X), torch.tensor(mem_Y)
    t0 = time.time()
    if t == 0: fit(plain_r, Xn, Yn, STEPS_PLAIN, mask=hi)
    else: fit(plain_r, Xn, Yn, STEPS_PLAIN, mask=hi, X2=MX, Y2=MY)
    rec["time_plain_replay"] = time.time() - t0
    # ours: one new expert for the group, then frozen; router from scratch, learns GROUP labels only
    t0 = time.time(); experts.append(freeze(fit(mlp(P, 128), Xn, Yn - lo, STEPS_EXPERT))); t1 = time.time()
    router = freeze(fit(mlp(t + 1), MX, MY // P, STEPS_ROUTER)); t2 = time.time()
    rec["time_expert"], rec["time_router"] = t1 - t0, t2 - t1
    # variant: expert that can say "not one of mine"; its saved drawings are held out of its training
    if t == 0: en = fit(mlp(P + 1, 128), Xn[keep], Yn[keep] - lo, STEPS_EXPERT)
    else: en = fit(mlp(P + 1, 128), Xn[keep], Yn[keep] - lo, STEPS_EXPERT, X2=MX[MY < lo], Y2=torch.full((int((MY < lo).sum()),), P))
    experts_n.append(freeze(en))
    saved = freeze(fit(mlp(hi), MX, MY, STEPS_ROUTER))

    X = torch.cat(Xte[:hi]); Y = torch.arange(hi).repeat_interleave(NTE); G = Y // P; N = len(X)
    with torch.no_grad():
        R = router(X).softmax(1)                                           # (N, groups)
        E = torch.stack([e(X).softmax(1) for e in experts], 1)             # (N, groups, P)
        EN = torch.stack([e(X).softmax(1) for e in experts_n], 1)          # (N, groups, P+1)
        tk = R.argmax(1)
        preds = {
            "plain": plain(X)[:, :hi].argmax(1), "plain_replay": plain_r(X)[:, :hi].argmax(1),
            "saved_only": saved(X).argmax(1),
            "ours": tk * P + E[torch.arange(N), tk].argmax(1),
            "ours_soft": (R[:, :, None] * E).flatten(1).argmax(1),
            "ours_notmine": (R[:, :, None] * EN[:, :, :P]).flatten(1).argmax(1),
            "ours_oracle": G * P + E[torch.arange(N), G].argmax(1)}
    rec["router_acc"] = (tk == G).float().mean().item()
    for k_, p in preds.items():
        ok = (p == Y).float(); rec[k_] = ok.mean().item(); rec[k_ + "_task1"] = ok[:P * NTE].mean().item()
    if (t + 1) in (1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100):
        Xb = torch.cat(Xtr[:hi]); Yb = torch.arange(hi).repeat_interleave(NTR)
        t0 = time.time(); big = fit(mlp(hi), Xb, Yb, STEPS_BIG); rec["time_big"] = time.time() - t0
        with torch.no_grad(): rec["big"] = (big(X).argmax(1) == Y).float().mean().item()
    log["steps"].append(rec)
    print(json.dumps({k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in rec.items()}), flush=True)
log["params"] = {"expert": sum(p.numel() for p in experts[0].parameters()),
                 "router_at_end": sum(p.numel() for p in router.parameters()),
                 "plain": sum(p.numel() for p in plain.parameters())}
json.dump(log, open(os.path.join(RESULTS, f"long_run_{args.groups}_k{args.k}_seed{args.seed}.json"), "w"))
