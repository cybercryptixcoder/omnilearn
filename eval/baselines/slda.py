"""Streaming linear discriminant analysis: running class means plus ONE shared covariance (dim x dim = 16k numbers),
both updated exactly from each lesson's rows, no saved drawings. Known strong, cheap continual-learning baseline.
Shrinkage picked on the validation split (see BASELINE_TUNING.md)."""
import torch
from _parts import env
SHRINK = env("SLDA_SHRINK", 0.01)
class SLDA:
    def __init__(s, n, dim):
        s.S, s.N = torch.zeros(n, dim, dtype=torch.float64), torch.zeros(n, dtype=torch.float64)
        s.XX, s.hi, s.dim = torch.zeros(dim, dim, dtype=torch.float64), 0, dim
    def learn(s, X, Y, lesson):
        X = X.double(); s.S.index_add_(0, Y, X); s.N.index_add_(0, Y, torch.ones(len(Y), dtype=torch.float64))
        s.XX += X.T @ X; s.hi = int(Y.max()) + 1
        M = s.S[:s.hi] / s.N[:s.hi, None]; n = s.N[:s.hi].sum()
        cov = (s.XX - (M * s.N[:s.hi, None]).T @ M) / n            # within-class covariance
        cov = (1 - SHRINK) * cov + SHRINK * torch.eye(s.dim, dtype=torch.float64) * cov.diagonal().mean()
        Pm = torch.linalg.inv(cov); s.W = (M @ Pm).float(); s.b = (-0.5 * (M @ Pm * M).sum(1)).float()
    def predict(s, X): return (X @ s.W.T + s.b).argmax(1)
def make(n, dim): return SLDA(n, dim)
