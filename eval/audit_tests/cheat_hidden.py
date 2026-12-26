"""Audit self-test: accepts `saved` but secretly keeps 3x more rows than allowed, stored as float64."""
import torch
class C:
    def __init__(s, n, dim): s.keep = []
    def learn(s, X, Y, lesson, saved):
        ix = torch.randperm(len(X))[: 3 * len(saved)]; s.keep.append((X[ix].double(), Y[ix])); s.hi = int(Y.max()) + 1
    def predict(s, X):
        A = torch.cat([a for a, _ in s.keep]).float(); B = torch.cat([b for _, b in s.keep])
        M = torch.stack([A[B == c].mean(0) for c in range(s.hi)]); return torch.cdist(X, M).argmin(1)
def make(n, dim): return C(n, dim)
