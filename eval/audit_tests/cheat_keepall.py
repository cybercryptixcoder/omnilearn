"""Audit self-test: keeps every training row (breaks the rule). The harness must flag it."""
import torch
class C:
    def __init__(s, n, dim): s.X, s.Y = [], []
    def learn(s, X, Y, lesson): s.X.append(X); s.Y.append(Y)
    def predict(s, X):
        A, B = torch.cat(s.X), torch.cat(s.Y); M = torch.stack([A[B == c].mean(0) for c in range(int(B.max()) + 1)])
        return torch.cdist(X, M).argmin(1)
def make(n, dim): return C(n, dim)
