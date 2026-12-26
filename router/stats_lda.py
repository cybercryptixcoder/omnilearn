"""Drop-in learner (shared bench.py interface): Gaussian classifier (LDA, equal priors) on random ReLU features,
computed from the SAME running sums as stats_router.py (D x D sum of outer products, per-class feature sums, counts).
Within-class scatter = sum(h h^T) - sum_c n_c mu_c mu_c^T, shrunk toward its mean variance by SL_SHRINK.
Score_c(x) = mu_c^T S^-1 h(x) - 0.5 mu_c^T S^-1 mu_c. Keeps no drawings. Knobs: SL_D (4096), SL_SHRINK (1e-3)."""
import os, torch
class StatsLDA:
    def __init__(s, n, dim, D=None, shrink=None, seed=0):
        s.D = D or int(os.environ.get("SL_D", 4096)); s.shrink = shrink or float(os.environ.get("SL_SHRINK", 1e-3))
        g = torch.Generator().manual_seed(seed); s.P = torch.randn(dim, s.D, generator=g) / dim ** 0.5
        s.G = torch.zeros(s.D, s.D, dtype=torch.float64); s.C = torch.zeros(s.D, n, dtype=torch.float64)
        s.n = torch.zeros(n, dtype=torch.float64); s.seen = 0; s.lesson_of = torch.zeros(n, dtype=torch.long)
    def h(s, X): return torch.relu(X.float() @ s.P)
    def learn(s, X, Y, lesson):
        for i in range(0, len(X), 4096):
            H = s.h(X[i:i + 4096]).double(); s.G += H.T @ H; s.C.index_add_(1, Y[i:i + 4096], H.T)
        s.n.index_add_(0, Y, torch.ones(len(Y), dtype=torch.float64))
        s.seen = max(s.seen, int(Y.max()) + 1); s.lesson_of[Y.unique()] = lesson; s.nl = lesson + 1
        n = s.n[:s.seen]; C = s.C[:, :s.seen]; Mu = C / n
        S = (s.G - Mu @ C.T) / n.sum(); S = S + s.shrink * S.diagonal().mean() * torch.eye(s.D, dtype=torch.float64)
        A = torch.cholesky_solve(Mu, torch.linalg.cholesky(S)); s.b = (-0.5 * (Mu * A).sum(0)).float(); s.A = A.float()
    def scores(s, X): return torch.cat([s.h(X[i:i + 8192]) @ s.A + s.b for i in range(0, len(X), 8192)])
    def predict(s, X): return s.scores(X).argmax(1)
    def route(s, X):
        lp = s.scores(X).log_softmax(1); out = torch.full((len(X), s.nl), -1e9)
        for l in range(s.nl):
            m = s.lesson_of[:s.seen] == l
            if m.any(): out[:, l] = torch.logsumexp(lp[:, m], 1)
        return out.argmax(1)
    def memory_report(s): return {"saved_rows": 0, "summary_floats": s.D * s.D + s.D * s.seen + s.seen, "params": s.P.numel()}
def make(n, dim): return StatsLDA(n, dim)
