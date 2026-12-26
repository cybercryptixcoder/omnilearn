"""Few-shot teaching on top of a well-taught system: does the summary head learn a new category from 5 drawings?
First NF lessons are taught with all 1200 drawings per category; the last lessons bring only `shots` drawings per category
(like a user teaching their own lesson). Compares the plain ridge head with class-balanced versions (each category's rows
weighted so every category counts the same; still exact running sums).
Usage: python3 exp7.py lookalike 0 feats_multi.pt 2048"""
import sys, json, time
from lib import *
kind, seed, fn, Dm = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
NF, NFS = 50, 10
FX = torch.load(f"{D}/data/{fn}") if fn != "v1" else None
f = (lambda c: FX[c].float()) if FX is not None else feat
groups = lessons(kind, seed)[:NF + NFS]; cats = [c for g in groups for c in g]; dim = f(cats[0]).shape[1]
g = torch.Generator().manual_seed(seed); Pm = torch.randn(dim, Dm, generator=g) / dim ** 0.5
h = lambda X: torch.relu(X @ Pm)
for shots in (5, 20):
    rng = np.random.RandomState(seed)
    Gs = {a: torch.zeros(Dm, Dm, dtype=torch.float64) for a in (0.0, 0.5, 1.0)}   # weight per row = n_c^-a * 1200^a
    Cs = {a: [] for a in Gs}
    for i, c in enumerate(cats):
        X = f(c)[:NTR] if i < NF * P else f(c)[rng.choice(NTR, shots, replace=False)]
        H = h(X).double(); n = len(X)
        for a in Gs:
            w = (NTR / n) ** a; Gs[a] += w * (H.T @ H); Cs[a].append(w * H.sum(0))
    Xt = torch.cat([f(c)[NTR:NTR + NTE] for c in cats]); Y = torch.arange(len(cats)).repeat_interleave(NTE)
    Ht = h(Xt); old = Y < NF * P
    ns = torch.tensor([NTR if i < NF * P else shots for i in range(len(cats))], dtype=torch.float64)
    variants = {f"bal{a}": (Gs[a], torch.stack(Cs[a], 1)) for a in Gs}
    variants["meantarget"] = (Gs[0.0], torch.stack(Cs[0.0], 1) / ns * NTR)          # unweighted Gram, class-mean targets
    variants["meantarget_halfbal"] = (Gs[0.5], torch.stack(Cs[0.0], 1) / ns * NTR)
    # LDA on the random features: within-class scatter from the same sums, class means, equal priors
    C0 = torch.stack(Cs[0.0], 1); Mu = C0 / ns; Sw = Gs[0.0] - (C0 / ns) @ C0.T; Ntot = ns.sum()
    for lamr in (1e-3, 1e-2, 1e-1):
        S = Sw / Ntot; S = S + lamr * S.diagonal().mean() * torch.eye(Dm, dtype=torch.float64)
        A = torch.linalg.solve(S, Mu); b = -0.5 * (Mu * A).sum(0)
        dof = torch.linalg.solve(S, Sw / Ntot).diagonal().sum()      # effective dimensions
        for corr in (0.0, 1.0):
          bb = b + corr * 0.5 * dof / ns
          p = (Ht.double() @ A + bb).argmax(1); ok = (p == Y).float()
          print(json.dumps({"shots": shots, "balance": f"rf_lda{lamr}_corr{corr}", "dof": round(dof.item(), 1), "all": round(ok.mean().item(), 4),
                          "old_cats": round(ok[old].mean().item(), 4), "new_fewshot_cats": round(ok[~old].mean().item(), 4)}), flush=True)
    continue
    for a, (Gm, Cm) in variants.items():
        for lam in (1.0, 1000.0):
            W = torch.linalg.solve(Gm + lam * torch.eye(Dm, dtype=torch.float64), Cm).float()
            p = (Ht @ W).argmax(1); ok = (p == Y).float()
            print(json.dumps({"feats": fn, "D": Dm, "shots": shots, "balance": a, "lam": lam, "all": round(ok.mean().item(), 4),
                              "old_cats": round(ok[old].mean().item(), 4), "new_fewshot_cats": round(ok[~old].mean().item(), 4)}), flush=True)
