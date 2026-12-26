"""Sweep of routers and combinations. Prints JSON lines per checkpoint.
Usage: python3 exp1.py lookalike 0   (grouping, seed)"""
import sys, json, time
from lib import *
kind, seed = sys.argv[1], int(sys.argv[2]); CHECK = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "10,30,60").split(",")]
T = max(CHECK)
torch.manual_seed(seed); rng = np.random.RandomState(seed)
groups, cats, Xtr, Xte = data(kind, seed, T)
G = Gauss(128); R2 = Ridge(128, 2048, seed); R8 = Ridge(128, 6144, seed)
experts, memX, memY = [], {5: [], 20: []}, []
out = []
for t in range(T):
    lo, hi = t * P, (t + 1) * P
    Xn = torch.cat(Xtr[lo:hi]); Yn = torch.arange(lo, hi).repeat_interleave(NTR)
    for c in range(lo, hi):
        G.add(Xtr[c]); R2.add(Xtr[c]); R8.add(Xtr[c])
        ix = rng.choice(NTR, 20, replace=False); memX[20].append(Xtr[c][ix]); memX[5].append(Xtr[c][ix[:5]]); memY.append(c)
    experts.append(fit(mlp(P, 128), Xn, Yn - lo, 300))
    if t + 1 not in CHECK: continue
    t0 = time.time()
    X = torch.cat(Xte[:hi]); Y = torch.arange(hi).repeat_interleave(NTE); Gt = Y // P; N = len(X); ng = t + 1
    with torch.no_grad():
        LE = torch.stack([e(X).log_softmax(1) for e in experts], 1)      # N, groups, P
    rec = {"kind": kind, "seed": seed, "lesson": t + 1, "oracle_expert": acc(LE[torch.arange(N), Gt].argmax(1), Gt * P + 0) if False else
           acc(Gt * P + LE[torch.arange(N), Gt].argmax(1), Y)}
    scorers = {}
    scorers["ncm"] = (ncm(G, X), 1.0)
    scorers["ncm_cos"] = (ncm(G, X, cos=True), 1.0)
    for sh in (0.01, 0.1):
        scorers[f"lda{sh}"] = (lda(G, X, sh), 1.0)
    for sh in (0.1, 0.3, 0.6):
        scorers[f"qda{sh}"] = (qda(G, X, sh), 1.0)
    for lam in (1.0, 30.0):
        R2.solve(lam); scorers[f"ridge2k_l{lam:g}"] = (R2.score(X), None)
    for lam in (1.0, 30.0):
        R8.solve(lam); scorers[f"ridge6k_l{lam:g}"] = (R8.score(X), None)
    # MLP router on saved rows (the current design), k = 5, 20
    for k in (5, 20):
        MX = torch.cat(memX[k]); MY = torch.tensor(memY).repeat_interleave(k)
        rnet = fit(mlp(ng), MX, MY // P, 400)
        with torch.no_grad(): rec[f"mlprouter_k{k}_router"] = acc(rnet(X).argmax(1), Gt); lr_ = rnet(X).log_softmax(1)
        rec[f"mlprouter_k{k}_overall_soft"] = acc((lr_[:, :, None] + LE).flatten(1).argmax(1), Y)
        rec[f"mlprouter_k{k}_overall_hard"] = acc(lr_.argmax(1) * P + LE[torch.arange(N), lr_.argmax(1)].argmax(1), Y)
    for name, (S, temp) in scorers.items():
        temps = [temp] if temp is not None else [0.02, 0.05, 0.1]
        rec[f"{name}_cat"] = acc(S.argmax(1), Y)
        for tau in temps:
            lp = (S / tau).log_softmax(1); lg = group_scores(lp); tg = lg.argmax(1); tag = name if temp is not None else f"{name}_t{tau}"
            rec[f"{tag}_router"] = acc(tg, Gt)
            rec[f"{tag}_hard"] = acc(tg * P + LE[torch.arange(N), tg].argmax(1), Y)
            rec[f"{tag}_soft"] = acc((lg[:, :, None] + LE).flatten(1).argmax(1), Y)
            for w in (0.5, 1.0, 2.0):
                rec[f"{tag}_prod{w}"] = acc((lp + w * LE.flatten(1)).argmax(1), Y)
            # two-stage: top-3 groups by router, re-rank by group-prob x expert
            top = lg.topk(min(3, ng), 1).indices; mask = torch.full_like(lg, -1e9).scatter(1, top, 0.0)
            rec[f"{tag}_top3prod"] = acc((lp + LE.flatten(1) + mask.repeat_interleave(P, 1)).argmax(1), Y)
    rec["eval_s"] = time.time() - t0
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
