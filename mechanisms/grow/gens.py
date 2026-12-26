"""Per-category models of old drawings ("generators"), all living at the frozen base layer.

Each generator is (fit(X, g) -> state, sample(state, n, g) -> X', numbers(state) -> how many numbers it stores).
X is the normalised 128-number base output used everywhere else. Some generators work in a power-transformed
space: raw base outputs are >= 0 and skewed; raw**0.5 is much closer to Gaussian (QDA on it gains ~3 points).

Shared covariance ("pooled within-category spread", one 128x128 matrix for the whole system, fixed size) is kept in
SHARED and updated as categories are fitted.
"""
import os, torch
from bench import DATA, POC

_np = os.path.join(DATA, "feat_norm.pt")
if not os.path.exists(_np): _np = os.path.join(POC, "weights", "feat_norm.pt")
_norm = torch.load(_np); MU, SD = _norm["mean"].float(), _norm["std"].float()
def raw_of(X): return (X * SD + MU).clamp_min(0)
def to_x(R): return (R - MU) / SD

POW = 0.5
def fwd(X, p): return raw_of(X) ** p if p != 1 else X
def back(Y, p): return to_x(Y.clamp_min(0) ** (1 / p)) if p != 1 else Y

SHARED = {}   # p -> {"S": sum of within-class scatter, "n": count}
def reset_shared(): SHARED.clear()
def _shared(p):
    s = SHARED.get(p)
    return s["S"] / max(s["n"], 1)

def gauss(p, shrink=0.05, to_pool=False):
    def fit(X, g):
        Y = fwd(X, p); mu = Y.mean(0); C = torch.cov(Y.T)
        s = SHARED.setdefault(p, {"S": torch.zeros(128, 128), "n": 0}); s["S"] += C * (len(Y) - 1); s["n"] += len(Y) - 1
        T = _shared(p) if to_pool else C.diagonal().mean() * torch.eye(128)
        C = (1 - shrink) * C + shrink * T + 1e-6 * torch.eye(128)
        return (mu, torch.linalg.cholesky(C))
    def sample(st, n, g):
        mu, Lc = st; return back(mu + torch.randn(n, 128, generator=g) @ Lc.T, p)
    return fit, sample, lambda st: 128 + 128 * 129 // 2

def spiked(p, r):
    """Category mean + its r strongest spread directions (with their variances); the remaining directions borrow
    the pooled within-category spread. Stores 128 + r*129 numbers per category (+ one shared 128x128)."""
    def fit(X, g):
        Y = fwd(X, p); mu = Y.mean(0); C = torch.cov(Y.T)
        s = SHARED.setdefault(p, {"S": torch.zeros(128, 128), "n": 0}); s["S"] += C * (len(Y) - 1); s["n"] += len(Y) - 1
        ev, V = torch.linalg.eigh(C); return (mu, V[:, -r:].clone(), ev[-r:].clamp_min(0).clone())
    def sample(st, n, g):
        mu, V, lam = st; Sh = _shared(p)
        Pp = torch.eye(128) - V @ V.T; Cr = Pp @ Sh @ Pp + 1e-6 * torch.eye(128)
        Lr = torch.linalg.cholesky(Cr)
        z = (torch.randn(n, r, generator=g) * lam.sqrt()) @ V.T + torch.randn(n, 128, generator=g) @ Lr.T
        return back(mu + z, p)
    return fit, sample, lambda st: 128 + r * 129

def saved(k):
    def fit(X, g): return X[torch.randperm(len(X), generator=g)[:k]].clone()
    def sample(st, n, g): return st
    return fit, sample, lambda st: st.numel()

def saved_jitter(k, p):
    """k saved rows, each blurred by the pooled within-category spread (scaled down) in power space."""
    def fit(X, g):
        Y = fwd(X, p); C = torch.cov(Y.T)
        s = SHARED.setdefault(p, {"S": torch.zeros(128, 128), "n": 0}); s["S"] += C * (len(Y) - 1); s["n"] += len(Y) - 1
        return X[torch.randperm(len(X), generator=g)[:k]].clone()
    def sample(st, n, g):
        Y = fwd(st, p); Lc = torch.linalg.cholesky(_shared(p) + 1e-6 * torch.eye(128))
        idx = torch.randint(len(Y), (n,), generator=g)
        return back(Y[idx] + 0.5 * torch.randn(n, 128, generator=g) @ Lc.T, p)
    return fit, sample, lambda st: st.numel()

GENS = {
    "saved20": saved(20), "saved65": saved(65),
    "gauss_raw": gauss(1), "gauss_sqrt": gauss(0.5), "gauss_p035": gauss(0.35),
    "gauss_raw_s0": gauss(1, 0.0), "gauss_sqrt_s0": gauss(0.5, 0.0), "gauss_p075_s0": gauss(0.75, 0.0),
    "gauss_sqrt_pool": gauss(0.5, 0.1, True), "gauss_raw_pool": gauss(1, 0.1, True),
    "spiked8_raw": spiked(1, 8), "spiked16_raw": spiked(1, 16), "spiked8_p075": spiked(0.75, 8),
    "spiked4_sqrt": spiked(0.5, 4), "spiked8_sqrt": spiked(0.5, 8), "spiked16_sqrt": spiked(0.5, 16), "spiked32_sqrt": spiked(0.5, 32),
    "saved20_jit_sqrt": saved_jitter(20, 0.5),
}
