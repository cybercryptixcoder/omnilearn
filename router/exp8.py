"""App regime: 150 teaching drawings per category, 18 lessons of 5 (90 categories), browser-sized heads.
Compares heads the app could run on v1b features (128) and the v1b multi read-out (640).
Usage: python3 exp8.py lookalike 0"""
import sys, json
from lib import *
kind, seed = sys.argv[1], int(sys.argv[2]); NT, T = 150, 18
FB = torch.load("/mnt/project-files/omnilearn-night/base/feats/v1_d30k_mlp.pt"); FM = torch.load(f"{D}/data/feats_multi_v1b.pt")
groups = lessons(kind, seed)[:T]; cats = [c for g in groups for c in g]
rng = np.random.RandomState(seed); idx = {c: rng.choice(NTR, NT, replace=False) for c in cats}
for fname, FX in (("v1b128", FB), ("v1b_multi", FM)):
    f = lambda c: FX[c].float(); dim = f(cats[0]).shape[1]
    Xtr = [f(c)[idx[c]] for c in cats]; Xte = torch.cat([f(c)[NTR:NTR + NTE] for c in cats]); Y = torch.arange(len(cats)).repeat_interleave(NTE)
    out = {"feats": fname}
    # Gaussian (LDA) directly on the read-out
    G = Gauss(dim)
    for X in Xtr: G.add(X)
    for sh in (0.01, 0.1, 0.3): out[f"lda_in_{sh}"] = acc(lda(G, Xte, sh).argmax(1), Y)
    out["ncm_cos"] = acc(ncm(G, Xte, cos=True).argmax(1), Y)
    for Dm in (1024, 2048):
        r = Ridge(dim, Dm, seed)
        for X in Xtr: r.add(X)
        for lam in (1.0, 300 / math.sqrt(len(cats)), 100.0):
            r.solve(lam); out[f"ridge{Dm}_l{lam:.0f}"] = acc(r.score(Xte).argmax(1), Y)
        C = torch.stack(r.C, 1); n = torch.full((len(cats),), float(NT), dtype=torch.float64); Mu = C / n
        Sw = (r.G - Mu @ C.T) / n.sum()
        for sh in (1e-3, 1e-2, 1e-1):
            S = Sw + sh * Sw.diagonal().mean() * torch.eye(Dm, dtype=torch.float64); A = torch.linalg.solve(S, Mu); b = -0.5 * (Mu * A).sum(0)
            out[f"rflda{Dm}_{sh}"] = acc((r.h(Xte).double() @ A + b).argmax(1), Y)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}), flush=True)
