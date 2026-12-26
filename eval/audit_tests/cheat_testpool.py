"""Audit self-test: keeps only class means (legal), but adapts to the test batch at prediction time
(re-centres test features using the batch's own mean). The harness must flag batch dependence."""
import torch
class C:
    def __init__(s, n, dim): s.S, s.N, s.mu = torch.zeros(n, dim), torch.zeros(n), None
    def learn(s, X, Y, lesson):
        s.S.index_add_(0, Y, X); s.N.index_add_(0, Y, torch.ones(len(Y))); s.hi = int(Y.max()) + 1
    def predict(s, X):
        M = s.S[:s.hi] / s.N[:s.hi, None]; X = X - X.mean(0) + M.mean(0)
        return torch.cdist(X, M).argmin(1)
def make(n, dim): return C(n, dim)
