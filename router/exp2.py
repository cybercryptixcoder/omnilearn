"""Improving the statistics-only classifier/router. Usage: python3 exp2.py lookalike 0 10,30,60"""
import sys, json, time
from lib import *
kind, seed = sys.argv[1], int(sys.argv[2]); CHECK = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "10,30,60").split(",")]
which = sys.argv[4].split(",") if len(sys.argv) > 4 else ["ridge", "standin", "big", "ens"]
T = max(CHECK); torch.manual_seed(seed)
groups, cats, Xtr, Xte = data(kind, seed, T)
# transformed inputs: sqrt of raw (power transform), then z-scored with base-category stats
Nr = torch.load(f"{D}/weights/feat_norm.pt")
def sq(X):  # X is normalised; undo, take sqrt (features are >=0 means of relus), renormalise roughly
    R = (X * Nr["std"] + Nr["mean"]).clamp_min(0).sqrt(); m = Nr["mean"].clamp_min(0).sqrt(); return (R - m) / (R.std(0, keepdim=True).detach() + 1e-3) if False else (R - m) * 3
G = Gauss(128)
ridges = {}
if "ridge" in which or "ens" in which:
    ridges = {"r6k": Ridge(128, 6144, seed), "r6k_sq": Ridge(128, 6144, seed), "r6k_b": Ridge(128, 6144, seed, bias=True),
              "r10k": Ridge(128, 10240, seed)}
    if "ens" in which: ridges.update({f"r4k_s{i}": Ridge(128, 4096, seed + 100 + i) for i in range(3)})
for t in range(T):
    lo, hi = t * P, (t + 1) * P
    for c in range(lo, hi):
        G.add(Xtr[c])
        for n, r in ridges.items(): r.add(sq(Xtr[c]) if n.endswith("_sq") else Xtr[c])
    if t + 1 not in CHECK: continue
    t0 = time.time()
    X = torch.cat(Xte[:hi]); Y = torch.arange(hi).repeat_interleave(NTE); Gt = Y // P; N = len(X); ng = t + 1
    rec = {"kind": kind, "seed": seed, "lesson": t + 1}
    S = {}
    for n, r in ridges.items():
        for lam in ((1.0, 10.0) if n == "r6k" else (1.0,)):
            r.solve(lam); s = r.score(sq(X) if n.endswith("_sq") else X); S[f"{n}_l{lam:g}"] = s
            rec[f"{n}_l{lam:g}_cat"] = acc(s.argmax(1), Y); rec[f"{n}_l{lam:g}_router"] = acc(group_scores((s / 0.05).log_softmax(1)).argmax(1), Gt)
    if "ens" in which:
        e = sum(S[f"r4k_s{i}_l1"] for i in range(3)); rec["ens3x4k_cat"] = acc(e.argmax(1), Y)
        q = qda(G, X, 0.1)
        for w in (0.002, 0.005, 0.01, 0.02):
            rec[f"r6k+qda_w{w}_cat"] = acc((S["r6k_l1"] + w * q).argmax(1), Y)
    if "standin" in which:
        # stand-in features: sample from each class's Gaussian (mean + shrunk covariance), train an MLP on them
        for nper, sh in ((1200, 0.1),):
            Xs, Ys = [], []
            for c in range(hi):
                Sg = 0.9 * G.cov[c] + sh * torch.eye(128, dtype=torch.float64) * G.cov[c].diagonal().mean()
                d = torch.distributions.MultivariateNormal(G.mu[c], covariance_matrix=Sg)
                Xs.append(d.sample((nper,)).float()); Ys.append(torch.full((nper,), c))
            Xs, Ys = torch.cat(Xs), torch.cat(Ys)
            net = fit(mlp(hi), Xs, Ys, 3000)
            with torch.no_grad(): o = net(X)
            rec[f"standin_mlp_n{nper}_cat"] = acc(o.argmax(1), Y); rec[f"standin_mlp_n{nper}_router"] = acc(group_scores(o.log_softmax(1)).argmax(1), Gt)
            net2 = fit(mlp(ng), Xs, Ys // P, 3000)
            with torch.no_grad(): rec[f"standin_grouprouter_n{nper}_router"] = acc(net2(X).argmax(1), Gt)
    if "big" in which:
        Xb = torch.cat(Xtr[:hi]); Yb = torch.arange(hi).repeat_interleave(NTR)
        big = fit(mlp(hi), Xb, Yb, 3000)
        with torch.no_grad(): o = big(X)
        rec["big_cat"] = acc(o.argmax(1), Y); rec["big_router"] = acc(group_scores(o.log_softmax(1)).argmax(1), Gt)
        bigg = fit(mlp(ng), Xb, Yb // P, 3000)
        with torch.no_grad(): rec["big_grouprouter"] = acc(bigg(X).argmax(1), Gt)
        big2 = fit(mlp(hi, 1024), Xb, Yb, 8000)
        with torch.no_grad(): rec["big1024_8k_cat"] = acc(big2(X).argmax(1), Y)
    rec["eval_s"] = round(time.time() - t0, 1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
