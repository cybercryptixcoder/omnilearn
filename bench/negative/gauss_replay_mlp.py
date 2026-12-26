"""Gaussian replay into a trained MLP head. After each lesson keep, per category, only a mean (dim) and a
covariance factor (dim x dim, shrunk toward the pooled one). Each lesson: continue training ONE MLP for a fixed
number of steps on the new lesson's real drawings plus pseudo-features sampled from every older category's Gaussian.
No drawings kept. Memory: classes x (dim + dim^2) numbers."""
import os, torch, torch.nn as nn, torch.nn.functional as F
torch.set_flush_denormal(True)
STEPS, H, BS, SHR = int(os.environ.get("GR_STEPS", 1500)), int(os.environ.get("GR_H", 1024)), 512, float(os.environ.get("GR_SHR", 0.3))
class L:
    def __init__(s, n, dim):
        torch.manual_seed(0); s.dim = dim
        s.net = nn.Sequential(nn.Linear(dim, H), nn.ReLU(), nn.Dropout(0.2), nn.Linear(H, n))
        s.opt = torch.optim.Adam(s.net.parameters(), 1e-3, weight_decay=1e-4)
        s.mu, s.Lc, s.pooled, s.npool, s.seen = [], [], torch.zeros(dim, dim), 0, 0
    def learn(s, X, Y, lesson):
        new = sorted(set(Y.tolist())); covs = []
        for c in new:
            x = X[Y == c]; m = x.mean(0); xc = x - m; C = xc.T @ xc / (len(x) - 1)
            s.pooled = (s.pooled * s.npool + C * len(x)) / (s.npool + len(x)); s.npool += len(x); covs.append((m, C))
        for m, C in covs:
            Cs = (1 - SHR) * C + SHR * s.pooled + 1e-3 * torch.eye(s.dim)
            s.mu.append(m); s.Lc.append(torch.linalg.cholesky(Cs))
        old = s.seen; s.seen = max(new) + 1
        Mu = torch.stack(s.mu); Lc = torch.stack(s.Lc); s.net.train()
        for st in range(STEPS):
            b = torch.randint(len(X), (BS // 2 if old else BS,)); x, y = X[b], Y[b]
            if old:
                yc = torch.randint(old, (BS // 2,)); z = torch.randn(BS // 2, s.dim, 1)
                xs = Mu[yc] + (Lc[yc] @ z).squeeze(-1); x = torch.cat([x, xs]); y = torch.cat([y, yc])
            loss = F.cross_entropy(s.net(x)[:, :s.seen], y); s.opt.zero_grad(); loss.backward(); s.opt.step()
        s.net.eval(); print("  learned", lesson, flush=True)
    def predict(s, X):
        with torch.no_grad(): return s.net(X)[:, :s.seen].argmax(1)
    def memory_report(s): return {"saved_rows": 0, "summary_floats": len(s.mu) * (s.dim + s.dim * s.dim), "params": sum(p.numel() for p in s.net.parameters())}
def make(n, dim): return L(n, dim)
