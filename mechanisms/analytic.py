"""Mechanism A: learning by accumulating statistics (no stored drawings, no router).

Each drawing's 128 base numbers are expanded into D random features h = [x, relu(x R + b)]
(R fixed random, drawn once). The learner keeps only two running sums:

    G = sum over every drawing ever seen of h h^T      (D x D, fixed size)
    Q = sum of h y^T, y = one-hot category             (D x categories, one column per category)

When a lesson arrives, its drawings are added to G and Q, then thrown away. Predictions use
W = (G + lam I)^-1 Q. Because sums do not care about order, the result after lesson t is
exactly the model you would get by training on all t lessons at once (checked below), so
nothing is forgotten and nothing is lost by learning in sequence. Zero drawings are saved.

Also measured: an LDA-style generative version (class means + one shared spread), i.e. route
each drawing to the category whose summary explains it best.

Usage: python3 analytic.py --groups lookalike --D 4096
"""
import argparse, json, os, time
import torch
from bench import *

ap = argparse.ArgumentParser()
ap.add_argument("--groups", default="lookalike"); ap.add_argument("--D", type=int, default=4096)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--tag", default="")
args = ap.parse_args()
L = lessons(args.groups)
torch.manual_seed(1000 + args.seed)
D0 = 128; Dr = args.D - D0
R = torch.randn(D0, Dr, dtype=torch.float64) * (args.scale / D0 ** 0.5)
bvec = torch.randn(Dr, dtype=torch.float64) * 0.5 * args.scale
def feat(X):
    X = X.double()
    return torch.cat([X, torch.relu(X @ R + bvec)], 1) if Dr > 0 else X

D = args.D; NC = L.T * L.P
G = torch.zeros(D, D, dtype=torch.float64); Q = torch.zeros(D, NC, dtype=torch.float64)
S = torch.zeros(D, NC, dtype=torch.float64); Ncnt = torch.zeros(NC, dtype=torch.float64)  # class sums for LDA
LAMS = [1e-1, 1, 10, 100, 1000, 1e4]

# choose lambda once, from lesson 1 only (80/20 split of lesson 1's own training drawings)
X1, Y1 = lesson_data(L, 0); H1 = feat(X1); perm = torch.randperm(len(H1)); a, b_ = perm[: int(.8 * len(H1))], perm[int(.8 * len(H1)):]
Ga = H1[a].T @ H1[a]; Qa = H1[a].T @ torch.nn.functional.one_hot(Y1[a], L.P).double()
val = {}
for lam in LAMS:
    W = torch.linalg.solve(Ga + lam * torch.eye(D, dtype=torch.float64), Qa)
    val[lam] = ((H1[b_] @ W).argmax(1) == Y1[b_]).double().mean().item()
LAM = max(val, key=val.get)
print("lambda picked on lesson 1:", LAM, val, flush=True)

log = {"groups": args.groups, "D": D, "lam": LAM, "lambda_val": val, "steps": []}
for t in range(L.T):
    t0 = time.time()
    X, Y = lesson_data(L, t); H = feat(X)
    G += H.T @ H; Q[:, Y.unique()] += (H.T @ torch.nn.functional.one_hot(Y, NC).double())[:, Y.unique()]
    S[:, Y.unique()] += (H.T @ torch.nn.functional.one_hot(Y, NC).double())[:, Y.unique()]; Ncnt += torch.bincount(Y, minlength=NC).double()
    upd = time.time() - t0
    if (t + 1) in CHECK:
        hi = (t + 1) * L.P
        Xt, Yt = test_upto(L, t); Ht = feat(Xt); g = Yt // L.P
        rec = {"task": t + 1, "update_s": round(upd, 2)}
        t1 = time.time()
        cho = torch.linalg.cholesky(G + LAM * torch.eye(D, dtype=torch.float64))
        W = torch.cholesky_solve(Q[:, :hi], cho); rec["solve_s"] = round(time.time() - t1, 2)
        pr = (Ht @ W).argmax(1)
        rec["analytic"] = (pr == Yt).double().mean().item()
        rec["analytic_lesson_right"] = ((pr // L.P) == g).double().mean().item()
        rec["analytic_within_lesson"] = ((Ht @ W).view(len(Ht), -1, L.P)[torch.arange(len(Ht)), g].argmax(1) == Yt % L.P).double().mean().item()
        for lam in LAMS:  # transparency: test accuracy for every lambda (not used to choose)
            W2 = torch.linalg.solve(G + lam * torch.eye(D, dtype=torch.float64), Q[:, :hi])
            rec[f"analytic_lam{lam:g}"] = ((Ht @ W2).argmax(1) == Yt).double().mean().item()
        # LDA in the same feature space: category means + one shared spread (with shrinkage)
        n = Ncnt[:hi].sum(); mu = S[:, :hi] / Ncnt[:hi]
        Sw = G - (S[:, :hi] / Ncnt[:hi]) @ S[:, :hi].T     # within-class scatter = sum hh^T - sum_c n_c mu_c mu_c^T
        Sw = Sw / n
        for sh in (1e-3, 1e-2, 1e-1):
            Sig = (1 - sh) * Sw + sh * torch.trace(Sw) / D * torch.eye(D, dtype=torch.float64)
            P_ = torch.linalg.solve(Sig, mu)                 # D x C
            sc = Ht @ P_ - 0.5 * (mu * P_).sum(0)
            rec[f"lda_sh{sh:g}"] = (sc.argmax(1) == Yt).double().mean().item()
        # check: same model trained on all lessons at once gives the same answer
        if (t + 1) in (10,):
            Xa = torch.cat(L.Xtr[:hi]); Ya = torch.arange(hi).repeat_interleave(NTR); Ha = feat(Xa)
            Wj = torch.linalg.solve(Ha.T @ Ha + LAM * torch.eye(D, dtype=torch.float64), Ha.T @ torch.nn.functional.one_hot(Ya, hi).double())
            rec["joint_max_weight_diff"] = (Wj - W).abs().max().item()
            rec["joint_acc"] = ((Ht @ Wj).argmax(1) == Yt).double().mean().item()
        log["steps"].append(rec)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(log, open(os.path.join(HERE, "results", f"analytic_{args.groups}_D{D}{args.tag}.json"), "w"))
