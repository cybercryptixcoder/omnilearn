"""Base v2: small residual doodle network (1.24M weights). Input (B,1,28,28) grayscale in [0,1]
(same as cl-poc common.to_tensor). Output: 256 numbers per drawing (global average pool of last stage).
Trained only on the 45 base categories of cl-poc/data/split.json."""
import torch, torch.nn as nn, torch.nn.functional as F

class Block(nn.Module):
    def __init__(s, cin, cout, stride=1):
        super().__init__()
        s.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); s.b1 = nn.BatchNorm2d(cout)
        s.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(cout)
        s.sc = None
        if stride != 1 or cin != cout:
            s.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
    def forward(s, x):
        y = F.relu(s.b1(s.c1(x))); y = s.b2(s.c2(y))
        return F.relu(y + (x if s.sc is None else s.sc(x)))

class BaseV2(nn.Module):
    def __init__(s, c0=32, w=(64, 128, 256), nb=(1, 1, 1)):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv2d(1, c0, 3, 1, 1, bias=False), nn.BatchNorm2d(c0), nn.ReLU(),
                               nn.Conv2d(c0, w[0], 3, 2, 1, bias=False), nn.BatchNorm2d(w[0]), nn.ReLU())  # 28 -> 14
        L, cin = [], w[0]
        for i, (c, n) in enumerate(zip(w, nb)):
            for j in range(n):
                L.append(Block(cin, c, 2 if (j == 0 and i > 0) else 1)); cin = c   # 14 -> 7 -> 4
        s.layers = nn.Sequential(*L); s.dim = cin
    def forward(s, x):                       # (B,1,28,28) in [0,1] -> (B,256)
        return s.layers(s.stem(x)).mean((2, 3))

def load_base_v2(path):
    m = BaseV2(); m.load_state_dict(torch.load(path, map_location="cpu")); m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m
