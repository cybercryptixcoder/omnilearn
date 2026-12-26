"""Shared pieces: data loading, the base network, feature extraction."""
import json, os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data"); WEIGHTS = os.path.join(ROOT, "weights")
RESULTS = os.path.join(ROOT, "results"); os.makedirs(RESULTS, exist_ok=True)
torch.set_num_threads(int(os.environ.get("THREADS", 4)))

def split():
    return json.load(open(os.path.join(DATA, "split.json")))

def load_cat(cat, n=None):
    a = np.load(os.path.join(DATA, "quickdraw", cat.replace(" ", "_") + ".npy"))
    return a if n is None else a[:n]

class Base(nn.Module):
    """Small doodle network. Its 128 output numbers describe a drawing.
    Trained once on 45 categories that never appear as tasks, then frozen."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.c3 = nn.Conv2d(64, 128, 3, padding=1)
        self.c4 = nn.Conv2d(128, 128, 3, padding=1)
    def forward(self, x):                       # x: (B,1,28,28) in [0,1]
        x = F.max_pool2d(F.relu(self.c1(x)), 2)  # 14x14
        x = F.max_pool2d(F.relu(self.c2(x)), 2)  # 7x7
        x = F.relu(self.c3(x))
        x = F.relu(self.c4(x))
        return x.mean((2, 3))                   # (B,128)

def to_tensor(a):
    return torch.tensor(a, dtype=torch.float32).view(-1, 1, 28, 28) / 255.0

def load_base():
    b = Base(); b.load_state_dict(torch.load(os.path.join(WEIGHTS, "base.pt"))); b.eval()
    for p in b.parameters(): p.requires_grad_(False)
    return b

@torch.no_grad()
def features(base, a, bs=2048):
    return torch.cat([base(to_tensor(a[i:i+bs])) for i in range(0, len(a), bs)])
