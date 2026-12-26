"""Proof 2: 100 doodle tasks in a row (3 new categories each, 300 in all).

Rules for every method: when a task arrives, its training drawings are
available; after the update they are thrown away, except `k` saved drawings
per category (the "memory"). Every method sees the same data in the same order.
All methods sit on the same frozen base (128 numbers per drawing).

Methods
  plain        one network, keeps training on each new task's drawings only
  plain+replay same network, also trains on the saved drawings each time
  saved-only   a network trained from scratch on the saved drawings only
  ours         new frozen expert per task + router retrained from scratch on saved drawings
  ours-oracle  same experts, but told the right task (perfect routing)
  big model    one network trained from scratch on ALL drawings of all tasks so far
               (breaks the rule: keeps everything; it is the ceiling)

Usage: python3 long_run.py --k 20 --seed 0
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import *

ap = argparse.ArgumentParser(); ap.add_argument("--k", type=int, default=20)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tasks", type=int, default=100)
ap.add_argument("--per-task", type=int, default=3); args = ap.parse_args()
torch.manual_seed(args.seed); rng = np.random.RandomState(args.seed)
NTR, NTE = 1200, 300
STEPS_EXPERT, STEPS_ROUTER, STEPS_PLAIN, STEPS_BIG, BS = 300, 400, 300, 3000, 256

# ---------- features (cached) ----------
cats = split()["tasks"][: args.tasks * args.per_task]
cache = os.path.join(DATA, "task_feats.pt")
if os.path.exists(cache): C = torch.load(cache)
else:
    base = load_base()
    C = {c: features(base, load_cat(c, NTR + NTE)) for c in split()["tasks"]}
    torch.save(C, cache)
norm = torch.load(os.path.join(WEIGHTS, "feat_norm.pt"))
order = rng.permutation(len(cats)) if args.seed else np.arange(len(cats))
cats = [cats[i] for i in order]
f = lambda c: (C[c] - norm["mean"]) / norm["std"]
Xtr = [f(c)[:NTR] for c in cats]; Xte = [f(c)[NTR:NTR+NTE] for c in cats]
T, P = args.tasks, args.per_task
task_of = lambda cls: cls // P

def mlp(o, h=256): return nn.Sequential(nn.Linear(128, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, o))

def fit(net, X, Y, steps, mask=None, X2=None, Y2=None):
    """Adam training for a fixed number of steps (fixed cost). Optional second
    source (X2,Y2) fills half of each batch (used for replay)."""
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); net.train()
    for _ in range(steps):
        if X2 is None: b = torch.randint(len(X), (BS,)); x, y = X[b], Y[b]
        else:
            b1 = torch.randint(len(X), (BS//2,)); b2 = torch.randint(len(X2), (BS//2,))
            x, y = torch.cat([X[b1], X2[b2]]), torch.cat([Y[b1], Y2[b2]])
        out = net(x)
        if mask is not None: out = out[:, :mask]
        loss = F.cross_entropy(out, y); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); return net

_xte = {}
@torch.no_grad()
def acc(pred_fn, upto):
    if upto not in _xte: _xte.clear(); _xte[upto] = torch.cat(Xte[:upto])
    X = _xte[upto]; Y = torch.arange(upto).repeat_interleave(NTE)
    p = pred_fn(X); return (p == Y).float().mean().item(), (p == Y).view(upto, NTE).float().mean(1)

plain, plain_r = mlp(T * P), mlp(T * P)
experts, experts_n, mem_X, mem_Y = [], [], [], []
log = {"k": args.k, "seed": args.seed, "tasks": T, "per_task": P, "categories": cats, "steps": []}
for t in range(T):
    lo, hi = t * P, (t + 1) * P
    Xn = torch.cat(Xtr[lo:hi]); Yn = torch.arange(lo, hi).repeat_interleave(NTR)
    rec = {"task": t + 1}
    # plain: trains on new task only
    t0 = time.time(); fit(plain, Xn, Yn, STEPS_PLAIN, mask=hi); rec["time_plain"] = time.time() - t0
    # save k drawings per new category (taken before the rest is thrown away)
    keep = torch.ones(len(Xn), dtype=torch.bool)
    for j, c in enumerate(range(lo, hi)):
        ix = rng.choice(NTR, args.k, replace=False); keep[j * NTR + ix] = False
        mem_X.append(Xtr[c][ix]); mem_Y += [c] * args.k
    MX, MY = torch.cat(mem_X), torch.tensor(mem_Y)
    # plain + replay
    if t == 0: fit(plain_r, Xn, Yn, STEPS_PLAIN, mask=hi)
    else: fit(plain_r, Xn, Yn, STEPS_PLAIN, mask=hi, X2=MX, Y2=MY)
    # ours: one new expert (then frozen) + router from scratch
    t0 = time.time()
    e = fit(mlp(P, 128), Xn, Yn - lo, STEPS_EXPERT)
    for p in e.parameters(): p.requires_grad_(False)
    experts.append(e)
    # variant: expert with a 4th output "not one of mine", negatives = saved drawings of earlier tasks
    # (the k saved drawings are held out of this expert's training, so the router sees honest outputs)
    if t == 0: en = fit(mlp(P + 1, 128), Xn[keep], Yn[keep] - lo, STEPS_EXPERT)
    else:
        oldX, oldY = MX[MY < lo], torch.full(((MY < lo).sum(),), P)
        en = fit(mlp(P + 1, 128), Xn[keep], Yn[keep] - lo, STEPS_EXPERT, X2=oldX, Y2=oldY)
    for q in en.parameters(): q.requires_grad_(False)
    experts_n.append(en); t1 = time.time()
    router = fit(mlp(t + 1), MX, MY // P, STEPS_ROUTER)
    rec["time_expert"], rec["time_router"] = t1 - t0, time.time() - t1
    # variant: router learns categories (fine labels), task score = sum over its categories
    router_f = fit(mlp(hi), MX, MY, STEPS_ROUTER)
    # variant: router also reads every expert's 4 outputs (its own view of "is this mine?")
    EN = lambda X: torch.cat([ex(X) for ex in experts_n], 1)
    RC = lambda X: torch.cat([X, EN(X)], 1)
    router_c = nn.Sequential(nn.Linear(128 + 4 * (t + 1), 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, t + 1))
    with torch.no_grad(): MXc = RC(MX)
    fit(router_c, MXc, MY // P, STEPS_ROUTER)
    # saved-only: from scratch on memory, same steps as the router
    saved = fit(mlp(hi), MX, MY, STEPS_ROUTER)

    _ec = {}
    def E(X):  # (N,tasks,P) expert probabilities, computed once per input batch
        if X.data_ptr() not in _ec:
            with torch.no_grad(): _ec[X.data_ptr()] = torch.stack([ex(X).softmax(1) for ex in experts], 1)
        return _ec[X.data_ptr()]
    def ours(X):
        tk = router(X).argmax(1); return tk * P + E(X)[torch.arange(len(X)), tk].argmax(1)
    def ours_soft(X):  # router probability x expert probability
        return (router(X).softmax(1)[:, :, None] * E(X)).flatten(1).argmax(1)
    def oracle(X, upto=hi):
        tk = torch.arange(upto).repeat_interleave(NTE) // P
        return tk * P + E(X)[torch.arange(len(X)), tk].argmax(1)
    def ours_fine(X):
        pt = router_f(X).softmax(1).view(len(X), t + 1, P).sum(2)
        return (pt[:, :, None] * E(X)).flatten(1).argmax(1)
    def ours_conf(X):
        with torch.no_grad(): pt = router_c(RC(X)).softmax(1)
        return (pt[:, :, None] * E(X)).flatten(1).argmax(1)
    acc(lambda X: X[:, 0], hi); Xall = _xte[hi]; Yall = torch.arange(hi).repeat_interleave(NTE)
    with torch.no_grad():
        rec["router_acc"] = (router(Xall).argmax(1) == Yall // P).float().mean().item()
        rec["router_fine_acc"] = (router_f(Xall).softmax(1).view(len(Xall), t + 1, P).sum(2).argmax(1) == Yall // P).float().mean().item()
        rec["router_conf_acc"] = (router_c(RC(Xall)).argmax(1) == Yall // P).float().mean().item()
    for name, fn in [("plain", lambda X: plain(X)[:, :hi].argmax(1)),
                     ("plain_replay", lambda X: plain_r(X)[:, :hi].argmax(1)),
                     ("saved_only", lambda X: saved(X).argmax(1)),
                     ("ours", ours), ("ours_soft", ours_soft), ("ours_fine", ours_fine), ("ours_conf", ours_conf), ("ours_oracle", oracle)]:
        a, per = acc(fn, hi); rec[name] = a
        rec[name + "_task1"] = per[:P].mean().item()
    if (t + 1) in (1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100):
        Xb = torch.cat(Xtr[:hi]); Yb = torch.arange(hi).repeat_interleave(NTR)
        t0 = time.time(); big = fit(mlp(hi), Xb, Yb, STEPS_BIG); rec["time_big"] = time.time() - t0
        rec["big"], _ = acc(lambda X: big(X).argmax(1), hi)
    log["steps"].append(rec)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
log["params"] = {"expert": sum(p.numel() for p in experts[0].parameters()),
                 "router_at_end": sum(p.numel() for p in router.parameters()),
                 "plain": sum(p.numel() for p in plain.parameters())}
json.dump(log, open(os.path.join(RESULTS, f"long_run_k{args.k}_seed{args.seed}.json"), "w"))
