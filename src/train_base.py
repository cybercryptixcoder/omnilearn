"""Pretrains the shared base on the 45 base categories (never used as tasks)."""
import os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import *

torch.manual_seed(0); np.random.seed(0)
cats = split()["base"]
X = np.concatenate([load_cat(c) for c in cats]); Y = np.concatenate([[i]*4000 for i in range(len(cats))])
idx = np.random.permutation(len(X)); X, Y = X[idx], Y[idx]
Xte, Yte, X, Y = X[:9000], Y[:9000], X[9000:], Y[9000:]
base = Base(); head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, len(cats)))
opt = torch.optim.AdamW(list(base.parameters()) + list(head.parameters()), 2e-3, weight_decay=1e-4)
EPOCHS, BS = 6, 256
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=EPOCHS * (len(X)//BS))

def augment(x):  # random shift/scale/rotation so hand-drawn input in the demo still looks familiar
    B = x.shape[0]; ang = (torch.rand(B)-.5)*0.4; sc = 1 + (torch.rand(B)-.5)*0.3
    t = (torch.rand(B, 2)-.5)*0.25
    th = torch.stack([torch.stack([sc*torch.cos(ang), -sc*torch.sin(ang), t[:,0]], 1),
                      torch.stack([sc*torch.sin(ang), sc*torch.cos(ang), t[:,1]], 1)], 1)
    return F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False)

for ep in range(EPOCHS):
    base.train(); head.train(); t = time.time(); perm = np.random.permutation(len(X))
    for i in range(0, len(X) - BS + 1, BS):
        b = perm[i:i+BS]; x = augment(to_tensor(X[b])); y = torch.tensor(Y[b])
        loss = F.cross_entropy(head(base(x)), y); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    base.eval(); head.eval()
    with torch.no_grad(): acc = (head(features(base, Xte)).argmax(1).numpy() == Yte).mean()
    print(f"epoch {ep} loss {loss.item():.3f} base-category test acc {acc:.3f} ({time.time()-t:.0f}s)", flush=True)
os.makedirs(WEIGHTS, exist_ok=True); torch.save(base.state_dict(), os.path.join(WEIGHTS, "base.pt"))
open(os.path.join(RESULTS, "base.txt"), "w").write(f"base trained on 45 categories, test accuracy {acc:.3f}\n")
