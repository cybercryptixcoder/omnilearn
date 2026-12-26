"""Drop-in router + classifier that keeps NO drawings (shared bench.py learner interface).

What it keeps: a fixed random projection (made once, from a seed), the running D x D sum of projected
features' outer products, and one D-long feature sum per category. After every lesson it solves one ridge
regression in closed form. The answer is exactly what you would get by fitting the same head on every drawing
ever seen at once, so nothing is forgotten, and each update costs the same (one D x D solve).

route(X) returns the lesson: the category scores are turned into probabilities and summed within each lesson,
so "which lesson" and "which category" come from the same head. Experts can be multiplied in on top
(combine(), with each expert's log-probabilities), but on the doodle benchmark they add < 0.5 points.

Known technique family: random-feature ridge / analytic continual learning (RanPAC, NeurIPS 2023; ACIL 2022).
Knobs (environment variables, so bench.py can run variants): SR_D (default 6144), SR_LAM (1.0), SR_TAU (0.05).
"""
import os, torch
P_PER_LESSON = 5

class StatsRouter:
    def __init__(s, n_classes, dim, D=None, lam=None, tau=None, seed=0):
        s.D = D or int(os.environ.get("SR_D", 6144)); s.lam = lam or float(os.environ.get("SR_LAM", 1.0))
        s.tau = tau or float(os.environ.get("SR_TAU", 0.05))
        g = torch.Generator().manual_seed(seed); s.P = torch.randn(dim, s.D, generator=g) / dim ** 0.5
        s.G = torch.zeros(s.D, s.D, dtype=torch.float64)          # sum of h h^T
        s.C = torch.zeros(s.D, n_classes, dtype=torch.float64)    # per-class sum of h
        s.seen = 0; s.lesson_of = torch.zeros(n_classes, dtype=torch.long); s.W = None
    def h(s, X): return torch.relu(X.float() @ s.P)
    def learn(s, X, Y, lesson):
        for i in range(0, len(X), 4096):
            H = s.h(X[i:i + 4096]).double(); s.G += H.T @ H; s.C.index_add_(1, Y[i:i + 4096], H.T)
        s.seen = max(s.seen, int(Y.max()) + 1); s.lesson_of[Y.unique()] = lesson; s.nl = lesson + 1
        A = s.G + s.lam * torch.eye(s.D, dtype=torch.float64)
        s.W = torch.cholesky_solve(s.C[:, :s.seen], torch.linalg.cholesky(A)).float()
    def scores(s, X): return torch.cat([s.h(X[i:i + 8192]) @ s.W for i in range(0, len(X), 8192)])
    def cat_logp(s, X): return (s.scores(X) / s.tau).log_softmax(1)
    def lesson_logp(s, X):
        lp = s.cat_logp(X); out = torch.full((len(X), s.nl), -1e9)
        for l in range(s.nl):
            m = s.lesson_of[:s.seen] == l
            if m.any(): out[:, l] = torch.logsumexp(lp[:, m], 1)
        return out
    def predict(s, X): return s.scores(X).argmax(1)
    def route(s, X): return s.lesson_logp(X).argmax(1)
    def combine(s, X, expert_logp, w=0.5):
        """expert_logp: (N, n_classes_seen) each expert's log-probabilities placed at its own categories."""
        return (s.cat_logp(X) + w * expert_logp).argmax(1)
    def memory_report(s): return {"saved_rows": 0, "summary_floats": s.D * s.D + s.D * s.seen, "params": s.P.numel()}

def make(n, dim): return StatsRouter(n, dim)
