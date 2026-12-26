"""Continual representation learning under the omnilearn rules, raw 28x28 drawings, lookalike lessons.

Modes (all keep k saved raw drawings per category; lesson drawings are used once when the lesson arrives):
  --upper c4|c34|all   which part of base v1 keeps learning (layers below are frozen; their output on saved
                       drawings is cached, which is equivalent to keeping the saved raw drawings)
  --beta B             feature-distillation weight (keep new 128 base numbers close to the previous base's)
  --steps S            training steps per lesson (batch = 128 lesson drawings + 64 saved drawings)
Heads evaluated every checkpoint:
  softmax  : the persistent linear head trained with the network (= plain replay baseline when beta=0, upper=all)
  frozen   : closed-form ridge head on random features of the FROZEN base v1 (the reference, 60.1 @30 lookalike)
  transport: closed-form ridge head on random features of the ADAPTING base; its running sums G (DxD) and Q (DxC)
             are carried into the new feature space after every base update by a control-variate estimator:
               G_new = A^T G_old A + (n_c/k) * sum_saved [phi_new phi_new^T - (A^T phi_old)(A^T phi_old)^T]
               Q_new[:,c] = A^T Q_old[:,c] + (n_c/k) * sum_saved_c [phi_new - A^T phi_old]
             A = ridge map old->new features fitted on the current lesson's drawings (seen under both bases),
             so the saved-drawing correction is an unbiased estimate of what the thrown-away drawings would give.
  oracle   : (diagnostic only, breaks rules) the same head with G,Q recomputed exactly from ALL training drawings
             in the current adapted feature space; shows representation gain vs. transport error.
Usage: python3 adapt.py --T 30 --upper c4 --beta 1 --steps 60 --tag x
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=30); ap.add_argument("--k", type=int, default=20)
ap.add_argument("--upper", default="c4"); ap.add_argument("--beta", type=float, default=1.0)
ap.add_argument("--steps", type=int, default=60); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--D", type=int, default=2048); ap.add_argument("--lam", type=float, default=100.0)
ap.add_argument("--lamA", type=float, default=1000.0); ap.add_argument("--every", type=int, default=5); ap.add_argument("--Afit", default="lesson")
ap.add_argument("--threads", type=int, default=1); ap.add_argument("--tag", default="")
ap.add_argument("--oracle", default="10,30,60"); ap.add_argument("--aug", type=int, default=0); ap.add_argument("--Gcorr", type=int, default=1); ap.add_argument("--Qcorr", type=int, default=1)
args = ap.parse_args()
os.environ["THREADS"] = str(args.threads)
sys.path.insert(0, "/mnt/project-files/cl-poc/src"); sys.path.insert(0, "/mnt/project-files/omnilearn-night/mechanisms")
from common import Base, to_tensor
from bench import lessons, CHECK
from rawdata import load, augment
torch.set_num_threads(args.threads); torch.manual_seed(0)
HERE = os.path.dirname(os.path.abspath(__file__))
L = lessons("lookalike"); cats = L.cats[: args.T * 5]; NC = len(cats); P = 5; k = args.k
norm = torch.load("/home/user/cl/feat_norm.pt"); MU, SD = norm["mean"].float(), norm["std"].float()

base0 = Base(); base0.load_state_dict(torch.load("/mnt/project-files/cl-poc/weights/base.pt")); base0.eval()
for p in base0.parameters(): p.requires_grad_(False)
def lower(m, x):   # frozen part
    if args.upper == "all": return x
    x = F.max_pool2d(F.relu(m.c1(x)), 2); x = F.max_pool2d(F.relu(m.c2(x)), 2)
    if args.upper == "c34": return x
    return F.relu(m.c3(x))
def upper(m, a):   # adapting part -> 128 numbers (normalised like the cached features)
    if args.upper == "all": f = m(a)
    else:
        if args.upper == "c34": a = F.relu(m.c3(a))
        f = F.relu(m.c4(a)).mean((2, 3))
    return (f - MU) / SD
net = Base(); net.load_state_dict(base0.state_dict())
train_params = [p for n, p in net.named_parameters() if args.upper == "all" or n.split(".")[0] in ({"c4"} if args.upper == "c4" else {"c3", "c4"})]
head = nn.Linear(128, NC); nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)
opt = torch.optim.AdamW(train_params + list(head.parameters()), args.lr, weight_decay=1e-4)

# random features, same recipe/seed as analytic.py (D=2048, lambda 100 picked on lesson 1 there)
g = torch.Generator().manual_seed(1000); D0 = 128; Dr = args.D - D0
torch.manual_seed(1000)
R = torch.randn(D0, Dr, dtype=torch.float64) * (1.0 / D0 ** 0.5); bvec = torch.randn(Dr, dtype=torch.float64) * 0.5
torch.manual_seed(0)
def phi(f): f = f.double(); return torch.cat([f, torch.relu(f @ R + bvec)], 1)

@torch.no_grad()
def batched(fn, X, bs=1024): return torch.cat([fn(X[i:i+bs]) for i in range(0, len(X), bs)])
def low_of(raw): return batched(lambda x: lower(base0, x), to_tensor(raw))   # cached lower activations
@torch.no_grad()
def feats(m, A): return batched(lambda a: upper(m, a.float()), A)

D = args.D; eye = torch.eye(D, dtype=torch.float64)
Gt = torch.zeros(D, D, dtype=torch.float64); Qt = torch.zeros(D, NC, dtype=torch.float64)   # transport head
Gf = torch.zeros(D, D, dtype=torch.float64); Qf = torch.zeros(D, NC, dtype=torch.float64)   # frozen reference
saved_A, saved_Y = [], []     # cached lower activations of the k saved drawings per category
test_A, test_Y = [], []       # scoring only
ncnt = torch.zeros(NC, dtype=torch.float64)
rng = np.random.RandomState(0)
oracle_at = {int(s) for s in args.oracle.split(",") if s}
log = {"args": vars(args), "steps": []}
dt = torch.float16 if args.upper != "all" else torch.float32

def acc(G, Q, Ft, Yt, hi):
    ev, V = torch.linalg.eigh(G)   # transported G can have small negative eigenvalues: clip them (PSD projection)
    W = V @ ((V.T @ Q[:, :hi]) / (ev.clamp(min=0) + args.lam)[:, None])
    return ((phi(Ft) @ W).argmax(1) == Yt).double().mean().item()

for t in range(args.T):
    t0 = time.time(); lo, hi = t * P, (t + 1) * P
    raws = [load(c) for c in cats[lo:hi]]
    Xl = low_of(np.concatenate([r[:1200] for r in raws])); Yl = torch.arange(lo, hi).repeat_interleave(1200)
    Xraw = torch.tensor(np.concatenate([r[:1200] for r in raws]))
    test_A.append(low_of(np.concatenate([r[1200:1500] for r in raws])).to(dt)); test_Y.append(torch.arange(lo, hi).repeat_interleave(300))
    # frozen reference head: exact sums on base v1
    Hf = phi(feats(base0 if True else net, Xl) if args.upper != "all" else batched(lambda a: upper(base0, a), Xl))
    Gf += Hf.T @ Hf; Qf[:, lo:hi] += (Hf.T @ F.one_hot(Yl - lo, P).double())
    del Hf
    SA = torch.cat(saved_A).float() if saved_A else None; SY = torch.cat(saved_Y) if saved_Y else None
    # --- 1. adapt the network on this lesson + saved drawings, distilling to the previous network
    old = Base(); old.load_state_dict(net.state_dict()); old.eval()
    for p in old.parameters(): p.requires_grad_(False)
    net.train(); ta = time.time(); nl = len(Xl)
    for s in range(args.steps):
        bi = torch.randint(0, nl, (128,)); xa, ya = Xl[bi], Yl[bi]
        if SA is not None:
            bj = torch.randint(0, len(SA), (64,)); xa = torch.cat([xa, SA[bj]]); ya = torch.cat([ya, SY[bj]])
        if args.upper == "all" and args.aug: xa = augment(xa)
        f = upper(net, xa); logits = head(f)[:, :hi]
        loss = F.cross_entropy(logits, ya)
        if args.beta > 0 and t > 0:
            with torch.no_grad(): fo = upper(old, xa)
            loss = loss + args.beta * ((f - fo) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); train_s = time.time() - ta
    # --- 2. carry the transport head's sums into the new feature space
    tb = time.time()
    if t > 0:
        Pl_old = phi(feats(old, Xl)); Pl_new = phi(feats(net, Xl))
        if args.Afit == "lesson": Ao, An = Pl_old, Pl_new
        else: Ao, An = torch.cat([Pl_old, phi(feats(old, SA))]), torch.cat([Pl_new, phi(feats(net, SA))])
        A = torch.linalg.solve(Ao.T @ Ao + args.lamA * eye, Ao.T @ An + args.lamA * eye)   # D x D, new ~ A^T old, ridge toward A = I
        So = phi(feats(old, SA)); Sn = phi(feats(net, SA)); Sp = So @ A           # saved drawings: old, new, predicted
        w = (ncnt[SY] / torch.bincount(SY, minlength=NC).double()[SY]).sqrt()      # each saved drawing stands for n_c/k
        Gt = A.T @ Gt @ A
        if args.Gcorr: Gt = Gt + (Sn * w[:, None]).T @ (Sn * w[:, None]) - (Sp * w[:, None]).T @ (Sp * w[:, None])
        Gt = 0.5 * (Gt + Gt.T)
        corr = torch.zeros(D, NC, dtype=torch.float64).index_add_(1, SY, ((Sn - Sp) * (w ** 2)[:, None]).T)
        Qt = A.T @ Qt + (corr if args.Qcorr else 0)
        resid = ((Pl_new - Pl_old @ A) ** 2).sum(1).mean().item() / (Pl_new ** 2).sum(1).mean().item()
        resid_s = ((Sn - Sp) ** 2).sum(1).mean().item() / (Sn ** 2).sum(1).mean().item()
        del Pl_old, Pl_new, Ao, An, So, Sn, Sp
    else: resid = resid_s = 0.0
    # --- 3. add this lesson exactly in the new space, keep k drawings per category
    Hn = phi(feats(net, Xl)); Gt += Hn.T @ Hn; Qt[:, lo:hi] += Hn.T @ F.one_hot(Yl - lo, P).double(); del Hn
    ncnt[lo:hi] = 1200
    for c in range(lo, hi):
        idx = torch.tensor(rng.choice(1200, k, replace=False)) + (c - lo) * 1200
        saved_A.append(Xl[idx].clone()); saved_Y.append(torch.full((k,), c))
    tr_s = time.time() - tb; lesson_s = time.time() - t0
    rec = {"task": t + 1, "train_s": round(train_s, 1), "transport_s": round(tr_s, 1), "lesson_s": round(lesson_s, 1),
           "resid_lesson": round(resid, 4), "resid_saved": round(resid_s, 4), "loss": round(loss.item(), 3)}
    if (t + 1) in CHECK or (t + 1) % args.every == 0:
        TA = torch.cat(test_A); TY = torch.cat(test_Y)
        Ft = feats(net, TA); F0 = feats(base0, TA) if args.upper != "all" else None
        if F0 is None: F0 = batched(lambda a: upper(base0, a), TA)
        with torch.no_grad(): rec["softmax"] = (head(Ft)[:, :hi].argmax(1) == TY).double().mean().item()
        rec["frozen"] = acc(Gf, Qf, F0, TY, hi); rec["transport"] = acc(Gt, Qt, Ft, TY, hi)
        if (t + 1) in oracle_at:   # diagnostic: exact sums in the adapted space (re-reads all training drawings)
            Go = torch.zeros(D, D, dtype=torch.float64); Qo = torch.zeros(D, NC, dtype=torch.float64)
            for c in range(hi):
                H = phi(feats(net, low_of(load(cats[c])[:1200]))); Go += H.T @ H; Qo[:, c] += H.sum(0)
            rec["oracle"] = acc(Go, Qo, Ft, TY, hi)
            rec["G_relerr"] = ((Gt - Go).norm() / Go.norm()).item(); rec["Q_relerr"] = ((Qt[:, :hi] - Qo[:, :hi]).norm() / Qo[:, :hi].norm()).item()
            rec["Q_relerr_old"] = ((Qt[:, :lo] - Qo[:, :lo]).norm() / Qo[:, :lo].norm()).item() if lo else 0
        print(json.dumps(rec), flush=True)
    else: print(json.dumps(rec), flush=True)
    log["steps"].append(rec)
    json.dump(log, open(os.path.join(HERE, f"results_adapt{args.tag}.json"), "w"), indent=1)
