"""Pixel-level experts: how accurate can one frozen expert per lesson be inside its own lesson?
Compares (oracle, told the right lesson): MLP on base-v1 features (old expert), MLP on 'multi' read-out,
fine-tuned copy of the base (layer 4 + head, or layers 3-4 + head). Usage: python3 exp6.py lookalike 0 8"""
import sys, json, time, copy
from lib import *
sys.path.insert(0, "/mnt/project-files/cl-poc/src")
from common import Base
kind, seed, NL = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
torch.manual_seed(seed)
SRC = "/mnt/project-files/cl-poc"
base = Base(); base.load_state_dict(torch.load(f"{D}/weights/base.pt")); base.eval()
FM = torch.load(f"{D}/data/feats_multi.pt")
def pix(c): return torch.tensor(np.load(f"{SRC}/data/quickdraw/{c.replace(' ', '_')}.npy")[:1500], dtype=torch.float32).view(-1, 1, 28, 28) / 255.0
class Expert(nn.Module):
    def __init__(s, train_from):
        super().__init__(); s.b = copy.deepcopy(base); s.head = nn.Linear(256, P); s.tf = train_from
        for n, p in s.b.named_parameters(): p.requires_grad_(int(n[1]) >= train_from)
    def forward(s, x):
        b = s.b; x = F.max_pool2d(F.relu(b.c1(x)), 2); x = F.max_pool2d(F.relu(b.c2(x)), 2)
        x = F.relu(b.c3(x)); x = F.relu(b.c4(x)); return s.head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))
def aug(x):
    if torch.rand(1) < 0.5: x = x.flip(3)
    dx, dy = np.random.randint(-2, 3, 2); return torch.roll(x, (int(dy), int(dx)), (2, 3))
def train_cnn(X, Y, train_from, steps=600, bs=128):
    e = Expert(train_from); opt = torch.optim.Adam([p for p in e.parameters() if p.requires_grad], 1e-3, weight_decay=1e-4)
    e.train()
    for i in range(steps):
        b = torch.randint(len(X), (bs,)); loss = F.cross_entropy(e(aug(X[b])), Y[b])
        opt.zero_grad(); loss.backward(); opt.step()
    e.eval(); return e
groups = lessons(kind, seed)
res = []
for t in range(NL):
    g = groups[t]; Ytr = torch.arange(P).repeat_interleave(NTR); Yte = torch.arange(P).repeat_interleave(NTE)
    r = {"lesson": t + 1, "cats": g}
    Xv1 = torch.cat([feat(c)[:NTR] for c in g]); Tv1 = torch.cat([feat(c)[NTR:] for c in g])
    m = fit(mlp(P, 128), Xv1, Ytr, 300); r["mlp_v1"] = acc(m(Tv1).argmax(1), Yte)
    Xm = torch.cat([FM[c][:NTR].float() for c in g]); Tm = torch.cat([FM[c][NTR:].float() for c in g])
    m = fit(mlp(P, 256, 640), Xm, Ytr, 600); r["mlp_multi"] = acc(m(Tm).argmax(1), Yte)
    Xp = torch.cat([pix(c)[:NTR] for c in g]); Tp = torch.cat([pix(c)[NTR:] for c in g])
    for tf in (4, 3):
        t0 = time.time(); e = train_cnn(Xp, Ytr, tf)
        with torch.no_grad(): r[f"cnn_from{tf}"] = acc(e(Tp).argmax(1), Yte); r[f"cnn_from{tf}_s"] = round(time.time() - t0, 1)
    print(json.dumps(r), flush=True); res.append(r)
for k in ("mlp_v1", "mlp_multi", "cnn_from4", "cnn_from3"):
    print(k, round(sum(x[k] for x in res) / len(res), 4))
