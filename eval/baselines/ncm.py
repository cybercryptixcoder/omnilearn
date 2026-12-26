"""Nearest class mean: keeps only the running mean of each category's features (128 numbers per category).
No saved drawings, nothing to forget, exact and order-independent. Cheapest summary baseline."""
import torch
class NCM:
    def __init__(s, n, dim): s.S, s.N, s.hi = torch.zeros(n, dim, dtype=torch.float64), torch.zeros(n, dtype=torch.float64), 0
    def learn(s, X, Y, lesson):
        s.S.index_add_(0, Y, X.double()); s.N.index_add_(0, Y, torch.ones(len(Y), dtype=torch.float64)); s.hi = int(Y.max()) + 1
    def predict(s, X):
        M = (s.S[:s.hi] / s.N[:s.hi, None]).float(); return torch.cdist(X, M).argmin(1)
def make(n, dim): return NCM(n, dim)
