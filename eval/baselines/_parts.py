"""Training helpers, identical to the repo's long_run_parts.py (Adam, fixed steps, half-batch replay)."""
import os, torch, torch.nn as nn, torch.nn.functional as F
BS = 256
def mlp(o, h=256, nin=128): return nn.Sequential(nn.Linear(nin, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, o))
def fit(net, X, Y, steps, mask=None, X2=None, Y2=None, lr=1e-3):
    opt = torch.optim.Adam(net.parameters(), lr, weight_decay=1e-4); net.train()
    for _ in range(steps):
        if X2 is None: b = torch.randint(len(X), (BS,)); x, y = X[b], Y[b]
        else:
            b1, b2 = torch.randint(len(X), (BS // 2,)), torch.randint(len(X2), (BS // 2,))
            x, y = torch.cat([X[b1], X2[b2]]), torch.cat([Y[b1], Y2[b2]])
        out = net(x)
        if mask is not None: out = out[:, :mask]
        loss = F.cross_entropy(out, y); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); return net
def freeze(net):
    for q in net.parameters(): q.requires_grad_(False)
    return net
def env(name, default): return type(default)(os.environ.get(name, default))
def steps_for(rows, lo=400, hi=4000, epochs=25):
    """Step rule for networks retrained from scratch on saved drawings, picked on the validation split:
    about 25 passes over the rows, at least 400 and at most 4000 steps."""
    return int(min(hi, max(lo, epochs * rows / BS)))
