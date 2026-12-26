"""Base stream: shared helpers. Data loading, configurable browser-sized base networks, augmentation, features."""
import json, os, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

W = "/home/user/w"
SHARED = "/home/user/w/shared_ro"
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
SPLIT = json.load(open(f"{W}/data/split.json"))
BASE_CATS, TASK_CATS = SPLIT["base"], SPLIT["tasks"]

def load_task(cat):  # first 1500 rows of a lesson category (rows 0-1199 train, 1200-1499 test)
    return np.load(f"{W}/data/quickdraw/{cat.replace(' ', '_')}.npy")[:1500]

def load_base_cat(cat, n=None, big=True):
    p = f"{W}/data/qd_big/{cat.replace(' ', '_')}.npy" if big else f"{W}/data/quickdraw/{cat.replace(' ', '_')}.npy"
    a = np.load(p, mmap_mode="r")
    return np.asarray(a if n is None else a[:n])

def to_t(a):
    return torch.from_numpy(np.ascontiguousarray(a)).float().view(-1, 1, 28, 28) / 255.0

# ---------------- networks ----------------
class ConvBN(nn.Sequential):
    def __init__(s, ci, co, stride=1):
        super().__init__(nn.Conv2d(ci, co, 3, stride, 1, bias=False), nn.BatchNorm2d(co))

class Block(nn.Module):
    """Residual block: relu(x + bn(conv(relu(bn(conv(x))))))."""
    def __init__(s, c):
        super().__init__(); s.a = ConvBN(c, c); s.b = ConvBN(c, c)
    def forward(s, x): return F.relu(x + s.b(F.relu(s.a(x))))

class Pool2(nn.Module):
    """2x2 max pool written as F.max_pool2d so integrator/export_graph.py (torch.fx) can export it."""
    def forward(s, x): return F.max_pool2d(x, 2)

class ResBase(nn.Module):
    """Browser-sized residual doodle net. widths per stage (28, 14, 7), blocks per stage, out dim."""
    def __init__(s, widths=(32, 64, 128), blocks=(1, 1, 2), dim=128):
        super().__init__()
        s.widths, s.blocks, s.dim = widths, blocks, dim
        L = [ConvBN(1, widths[0]), nn.ReLU()]
        for i, (w, nb) in enumerate(zip(widths, blocks)):
            if i > 0: L += [Pool2(), ConvBN(widths[i - 1], w), nn.ReLU()]
            L += [Block(w) for _ in range(nb)]
        s.body = nn.Sequential(*L)
        s.proj = nn.Linear(widths[-1], dim) if dim != widths[-1] else None
    def forward(s, x):
        f = s.body(x).mean((2, 3))
        return s.proj(f) if s.proj is not None else f

class V1(nn.Module):  # the original base (omnilearn src/common.py Base), for comparison
    def __init__(s):
        super().__init__()
        s.c1 = nn.Conv2d(1, 32, 3, padding=1); s.c2 = nn.Conv2d(32, 64, 3, padding=1)
        s.c3 = nn.Conv2d(64, 128, 3, padding=1); s.c4 = nn.Conv2d(128, 128, 3, padding=1); s.dim = 128
    def forward(s, x):
        x = F.max_pool2d(F.relu(s.c1(x)), 2); x = F.max_pool2d(F.relu(s.c2(x)), 2)
        return F.relu(s.c4(F.relu(s.c3(x)))).mean((2, 3))

def make_net(cfg):
    if cfg["arch"] == "v1": return V1()
    return ResBase(tuple(cfg["widths"]), tuple(cfg["blocks"]), cfg["dim"])

def macs(net):
    tot = 0
    def hook(m, i, o):
        nonlocal tot
        if isinstance(m, nn.Conv2d): tot += o.numel() * m.in_channels * 9 // m.groups
        if isinstance(m, nn.Linear): tot += m.in_features * m.out_features
    hs = [m.register_forward_hook(hook) for m in net.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad(): net.eval()(torch.zeros(1, 1, 28, 28))
    for h in hs: h.remove()
    return tot

# ---------------- augmentation ----------------
def augment(x, strength=1.0, flip=True, thick=True):
    B = x.shape[0]
    ang = (torch.rand(B) - .5) * 0.5 * strength
    sc = 1 + (torch.rand(B) - .5) * 0.35 * strength
    asp = 1 + (torch.rand(B) - .5) * 0.2 * strength
    sh = (torch.rand(B) - .5) * 0.3 * strength
    t = (torch.rand(B, 2) - .5) * 0.25 * strength
    fl = torch.where(torch.rand(B) < 0.5, -1.0, 1.0) if flip else torch.ones(B)
    c, s_ = torch.cos(ang), torch.sin(ang)
    a11, a12 = sc * asp * c * fl, -sc * s_ + sh
    a21, a22 = sc * asp * s_ * fl, sc * c / asp
    th = torch.stack([torch.stack([a11, a12, t[:, 0]], 1), torch.stack([a21, a22, t[:, 1]], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False)
    if thick:  # change stroke thickness on a quarter of the batch each way
        r = torch.rand(B)
        d = F.max_pool2d(x, 3, 1, 1); e = -F.max_pool2d(-x, 3, 1, 1)
        x = torch.where((r < .2)[:, None, None, None], d, torch.where((r > .85)[:, None, None, None], e, x))
    return x

# ---------------- features ----------------
@torch.no_grad()
def feats(net, a, bs=1024):
    net.eval()
    return torch.cat([net(to_t(a[i:i + bs])) for i in range(0, len(a), bs)])

def save_net(net, cfg, path, norm):
    torch.save({"cfg": cfg, "state": net.state_dict(), "norm": norm}, path)

def load_net(path):
    d = torch.load(path); net = make_net(d["cfg"]); net.load_state_dict(d["state"]); net.eval()
    for p in net.parameters(): p.requires_grad_(False)
    return net, d["cfg"], d["norm"]

@torch.no_grad()
def base_norm(net, n=500):
    Fb = torch.cat([feats(net, load_base_cat(c, n, big=False)) for c in BASE_CATS])
    return {"mean": Fb.mean(0), "std": Fb.std(0) + 1e-3}
