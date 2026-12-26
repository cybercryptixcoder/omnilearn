"""Router stream: shared pieces. Same lessons and data as the shared bench.py (seed 0, 60 x 5, both groupings)."""
import json, os, math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
D = os.environ.get("CLDATA", "/home/user/work")
NTR, NTE, P = 1200, 300, 5
split = json.load(open(f"{D}/data/split.json")); ALLC = split["tasks"]
_C = torch.load(f"{D}/data/task_feats.pt"); _N = torch.load(f"{D}/weights/feat_norm.pt")
def feat(c): return ((_C[c] - _N["mean"]) / _N["std"]).float()
def raw(c): return _C[c].float()

def lessons(kind, seed=0):
    rng = np.random.RandomState(seed); pool = [ALLC[i] for i in rng.permutation(len(ALLC))][: 60 * P]
    if kind == "random": return [pool[i * P:(i + 1) * P] for i in range(60)]
    M = torch.stack([feat(c)[:NTR].mean(0) for c in pool]); M = M / M.norm(dim=1, keepdim=True)
    left, groups = list(range(len(pool))), []
    while left:
        x = left[0]; rest = sorted(left[1:], key=lambda j: -(M[x] @ M[j]).item())[: P - 1]
        g = [x] + rest; groups.append([pool[j] for j in g]); left = [j for j in left if j not in g]
    return [groups[i] for i in rng.permutation(len(groups))]

def data(kind, seed=0, T=60, f=feat):
    groups = lessons(kind, seed)[:T]; cats = [c for g in groups for c in g]
    Xtr = [f(c)[:NTR] for c in cats]; Xte = [f(c)[NTR:NTR + NTE] for c in cats]
    return groups, cats, Xtr, Xte

BS = 256
def mlp(o, h=256, nin=128): return nn.Sequential(nn.Linear(nin, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, o))
def fit(net, X, Y, steps, X2=None, Y2=None, lr=1e-3, wd=1e-4):
    opt = torch.optim.Adam(net.parameters(), lr, weight_decay=wd); net.train()
    for _ in range(steps):
        if X2 is None: b = torch.randint(len(X), (BS,)); x, y = X[b], Y[b]
        else:
            b1, b2 = torch.randint(len(X), (BS // 2,)), torch.randint(len(X2), (BS // 2,))
            x, y = torch.cat([X[b1], X2[b2]]), torch.cat([Y[b1], Y2[b2]])
        loss = F.cross_entropy(net(x), y); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    for q in net.parameters(): q.requires_grad_(False)
    return net

class Gauss:
    """Per-class mean, per-class covariance and a running shared covariance. Keeps no rows."""
    def __init__(s, dim):
        s.mu, s.cov, s.n = [], [], []; s.S = torch.zeros(dim, dim, dtype=torch.float64); s.N = 0; s.dim = dim
    def add(s, X):
        X = X.double(); m = X.mean(0); Z = X - m
        s.mu.append(m); s.cov.append(Z.T @ Z / (len(X) - 1)); s.n.append(len(X)); s.S += Z.T @ Z; s.N += len(X) - 1
    def shared(s): return s.S / max(s.N, 1)

def ncm(G, X, cos=False):
    M = torch.stack(G.mu).float()
    if cos: return F.normalize(X, dim=1) @ F.normalize(M, dim=1).T * 20
    return -torch.cdist(X, M) ** 2 / 2

def lda(G, X, shrink=0.1):
    S = G.shared(); S = (1 - shrink) * S + shrink * torch.eye(G.dim, dtype=torch.float64) * S.diagonal().mean()
    M = torch.stack(G.mu); W = torch.linalg.solve(S, M.T)        # dim x C
    b = -0.5 * (M * W.T).sum(1)
    return (X.double() @ W + b).float()

def qda(G, X, shrink=0.5, mix_shared=0.0, chunk=8192):
    """Per-class Gaussian log-likelihood with covariance shrunk toward the identity (FeCAM-style) / shared cov."""
    Sh = G.shared(); out = torch.empty(len(X), len(G.mu))
    Xd = X.double()
    for c, (m, S) in enumerate(zip(G.mu, G.cov)):
        S = (1 - mix_shared) * S + mix_shared * Sh
        S = (1 - shrink) * S + shrink * torch.eye(G.dim, dtype=torch.float64) * S.diagonal().mean()
        L = torch.linalg.cholesky(S); Z = torch.linalg.solve_triangular(L, (Xd - m).T, upper=False)
        out[:, c] = (-0.5 * (Z ** 2).sum(0) - torch.log(L.diagonal()).sum()).float()
    return out

class Ridge:
    """Random ReLU features + exact ridge from running sums (RanPAC / analytic learning). No rows kept."""
    def __init__(s, dim, D=2048, seed=0, act="relu", bias=False):
        g = torch.Generator().manual_seed(seed); s.P = torch.randn(dim, D, generator=g) / dim ** 0.5
        s.b = (torch.randn(D, generator=g) * 0.5) if bias else torch.zeros(D)
        s.act = act; s.D = D
        s.G = torch.zeros(D, D, dtype=torch.float64); s.C = []; s.mean_h = torch.zeros(D, dtype=torch.float64)
    def h(s, X):
        Z = X @ s.P + s.b
        return torch.relu(Z) if s.act == "relu" else (torch.tanh(Z) if s.act == "tanh" else Z)
    def add(s, X):  # X rows of ONE class
        H = s.h(X).double(); s.G += H.T @ H; s.C.append(H.sum(0))
    def solve(s, lam=1.0):
        C = torch.stack(s.C, 1); s.W = torch.linalg.solve(s.G + lam * torch.eye(s.D, dtype=torch.float64), C).float()
    def score(s, X): return s.h(X) @ s.W

def group_scores(cat_logp, P=P):
    """cat log-probs (N, C) -> group log-probs (N, C/P) by log-sum-exp within each group."""
    N, C = cat_logp.shape
    return torch.logsumexp(cat_logp.view(N, C // P, P), 2)

def acc(pred, Y): return (pred == Y).float().mean().item()
