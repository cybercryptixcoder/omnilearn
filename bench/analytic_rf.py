"""Reference learner (integrator's first find): random-feature expansion + closed-form ridge head.
Keeps NO drawings: only a D x D sum of feature outer products and a D x classes sum of features per class
(fixed size; a lesson's update is exact and costs the same every time). Result is identical to training this
linear head on all data ever seen at once, so it cannot forget. Known technique (RanPAC 2023, ACIL 2022)."""
import torch
import os
D, LAM = int(os.environ.get("RF_D", 2048)), float(os.environ.get("RF_LAM", 1.0))
class Analytic:
    def __init__(s, ncls, dim):
        g = torch.Generator().manual_seed(0); s.P = torch.randn(dim, D, generator=g) / dim ** 0.5
        s.G = torch.zeros(D, D, dtype=torch.float64); s.C = torch.zeros(D, ncls, dtype=torch.float64); s.seen = 0
    def h(s, X): return torch.relu(X @ s.P)
    def learn(s, X, Y, lesson):
        H = s.h(X).double(); s.G += H.T @ H; s.C.index_add_(1, Y, H.T); s.seen = int(Y.max()) + 1
        s.W = torch.linalg.solve(s.G + LAM * torch.eye(D, dtype=torch.float64), s.C[:, :s.seen]).float()
    def predict(s, X): return (s.h(X) @ s.W).argmax(1)
    def memory_report(s): return {"saved_rows": 0, "summary_floats": D * D + D * s.C.shape[1], "params": s.P.numel()}
def make(n, dim): return Analytic(n, dim)
