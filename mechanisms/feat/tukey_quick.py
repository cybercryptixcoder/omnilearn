# quick check: does a power transform of the (non-negative) base outputs help a Gaussian classifier in base space?
import sys; sys.path.insert(0, "/mnt/project-files/omnilearn-night/mechanisms/feat")
from core import *
L = lessons("lookalike"); norm = torch.load("/home/user/cl/feat_norm.pt")
raw = lambda X: (X * norm["std"] + norm["mean"]).clamp(min=0)
print("min raw", min(raw(x).min().item() for x in L.Xtr[:20]))
def lda_acc(tr, va, hi, sh=1e-3):
    mus = torch.stack([x.double().mean(0) for x in tr[:hi]]); Sw = sum(((x.double() - m).T @ (x.double() - m)) for x, m in zip(tr[:hi], mus)) / sum(len(x) for x in tr[:hi])
    A = (1 - sh) * Sw + sh * torch.trace(Sw) / 128 * torch.eye(128, dtype=torch.float64); Pm = torch.linalg.solve(A, mus.T)
    X = torch.cat(va[:hi]).double(); Y = torch.arange(hi).repeat_interleave(len(va[0]))
    return ((X @ Pm - 0.5 * (mus.T * Pm).sum(0)).argmax(1) == Y).double().mean().item()
for beta in (1.0, 0.75, 0.5, 0.35, 0.25):
    f = lambda X: raw(X) ** beta
    tr0 = [f(x[:VA]) for x in L.Xtr]; m = torch.cat(tr0[:5]).mean(0); s = torch.cat(tr0[:5]).std(0) + 1e-6
    tr = [(x - m) / s for x in tr0]; va = [(f(x[VA:NTR]) - m) / s for x in L.Xtr]
    print("beta", beta, "val LDA@60", round(lda_acc(tr, va, 300), 4), "@30", round(lda_acc(tr, va, 150), 4), flush=True)
