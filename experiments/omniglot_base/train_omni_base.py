"""Base v1 architecture trained on the 45 base Quick, Draw! categories AND 1,623 Omniglot handwritten-character
classes (rendered from strokes in the app's drawing style). No lesson category is used."""
import sys, os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "/home/user/omnilearn/src"); from common import *
torch.set_flush_denormal(True); torch.manual_seed(0); np.random.seed(0)
EP = int(os.environ.get("EP", 8)); OUT = os.environ.get("OUT", "/home/user/omni/work/base_omni.pt")
cats = split()["base"]
Xq = np.concatenate([load_cat(c) for c in cats]); Yq = np.concatenate([[i] * 4000 for i in range(len(cats))])
o = np.load("/home/user/omni/work/omniglot28.npz"); Xo, Yo = o["x"], o["y"].astype(np.int64)
pq = np.random.permutation(len(Xq)); Xqte, Yqte = Xq[pq[:9000]], Yq[pq[:9000]]; Xq, Yq = Xq[pq[9000:]], Yq[pq[9000:]]
base = Base(); hq = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 45)); ho = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 1623))
params = list(base.parameters()) + list(hq.parameters()) + list(ho.parameters())
BS = 256; steps = EP * ((len(Xq) + len(Xo)) // BS)
opt = torch.optim.AdamW(params, 2e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
def augment(x):
    B = x.shape[0]; ang = (torch.rand(B) - .5) * 0.4; sc = 1 + (torch.rand(B) - .5) * 0.3; t = (torch.rand(B, 2) - .5) * 0.25
    th = torch.stack([torch.stack([sc * torch.cos(ang), -sc * torch.sin(ang), t[:, 0]], 1), torch.stack([sc * torch.sin(ang), sc * torch.cos(ang), t[:, 1]], 1)], 1)
    return F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False)
fq = len(Xq) / (len(Xq) + len(Xo)); step = 0
for ep in range(EP):
    base.train(); hq.train(); ho.train(); t0 = time.time()
    for it in range(steps // EP):
        nq = int(BS * fq); bq = np.random.randint(len(Xq), size=nq); bo = np.random.randint(len(Xo), size=BS - nq)
        x = augment(to_tensor(np.concatenate([Xq[bq], Xo[bo]]))); f = base(x)
        loss = F.cross_entropy(hq(f[:nq]), torch.tensor(Yq[bq])) * fq + F.cross_entropy(ho(f[nq:]), torch.tensor(Yo[bo])) * (1 - fq)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    base.eval(); hq.eval()
    with torch.no_grad(): acc = (hq(features(base, Xqte)).argmax(1).numpy() == Yqte).mean()
    print(f"epoch {ep} loss {loss.item():.3f} base-cat acc {acc:.3f} {time.time()-t0:.0f}s", flush=True)
torch.save(base.state_dict(), OUT)
# features for the bench: normalised by the base categories' statistics
Fb = torch.cat([features(base, load_cat(c, 500)) for c in cats]); norm = {"mean": Fb.mean(0), "std": Fb.std(0) + 1e-3}
torch.save(norm, OUT.replace(".pt", "_norm.pt"))
Ft = {c: (features(base, load_cat(c, 1500)) - norm["mean"]) / norm["std"] for c in split()["tasks"]}
torch.save(Ft, OUT.replace(".pt", "_taskfeats.pt")); print("done")
