"""Train a base on the 45 base categories only. Config is a JSON string or file.
Keys: name, arch (v1|res), widths, blocks, dim, n_per_cat, samples (total training drawings seen), bs, lr,
      head (linear|mlp), loss (ce|cos), ls (label smoothing), aug (strength), mix (0..1 mixup prob),
      supcon (weight of a supervised-contrastive term on two views), seed
Writes weights/<name>.pt (net + feature normalisation measured on base categories) and logs base-category accuracy.
"""
import sys, json, time, os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from lib import *

DEF = dict(arch="res", widths=[32, 64, 128], blocks=[1, 1, 2], dim=128, n_per_cat=30000, samples=1_000_000, bs=256,
           lr=2e-3, wd=5e-4, head="linear", loss="ce", ls=0.0, aug=1.0, flip=True, supcon=0.0, temp=0.1, seed=0, hold=1000,
           synth=[], synth_w=1.0, synth_cls=64, synth_per=4, proto_s=10.0, real=True, inst_w=0.0, inst_n=128, proj_layers=2, proj_w=512, thick=True, pdrop=0.0)
cfg = dict(DEF); a = sys.argv[1]
cfg.update(json.load(open(a)) if os.path.exists(a) else json.loads(a))
torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
K = len(BASE_CATS); n = cfg["n_per_cat"]; hold = cfg["hold"]
t0 = time.time()
arrs = [load_base_cat(c, None if n > 4000 else 4000) for c in BASE_CATS]
Xte = np.concatenate([x[-hold:][:300] for x in arrs]); Yte = np.repeat(np.arange(K), 300)
X = np.concatenate([x[:min(n, len(x) - hold)] for x in arrs]); Y = np.concatenate([[i] * min(n, len(x) - hold) for i, x in enumerate(arrs)])
del arrs
SX = np.concatenate([np.load(p) for p in cfg["synth"]]) if cfg["synth"] else None
if SX is not None: SPER = 24; SNC = len(SX) // SPER; print("synthetic categories", SNC, flush=True)
print(f"data {X.shape} in {time.time()-t0:.0f}s", flush=True)

net = make_net(cfg); D = cfg["dim"]
if cfg["head"] == "mlp":
    L, i_ = [], D
    for _ in range(cfg["proj_layers"]): L += [nn.Linear(i_, cfg["proj_w"]), nn.BatchNorm1d(cfg["proj_w"]), nn.ReLU()]; i_ = cfg["proj_w"]
    if cfg["pdrop"] > 0: L.append(nn.Dropout(cfg["pdrop"]))
    proj = nn.Sequential(*L); hd = i_
else:
    proj, hd = nn.Identity(), D
if cfg["loss"] == "cos":
    Wc = nn.Parameter(torch.randn(K, hd) * 0.01); cls = None
else:
    cls = nn.Linear(hd, K); Wc = None
params = list(net.parameters()) + list(proj.parameters()) + (list(cls.parameters()) if cls else [Wc])
cproj = nn.Sequential(nn.Linear(D, 256), nn.ReLU(), nn.Linear(256, 128)) if cfg["supcon"] > 0 else None
if cproj: params += list(cproj.parameters())
opt = torch.optim.AdamW(params, cfg["lr"], weight_decay=cfg["wd"])
BS = cfg["bs"]; steps = cfg["samples"] // BS
sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=steps, pct_start=0.15)
print(f"cfg {json.dumps(cfg)}\nparams {sum(p.numel() for p in net.parameters())} macs {macs(net)} steps {steps}", flush=True)

def logits(z):
    if Wc is not None: return 16.0 * F.normalize(z, dim=1) @ F.normalize(Wc, dim=1).T
    return cls(z)

def proto_loss(f, ncls, per, s):
    """Episode: per category half the drawings are support (mean = prototype), half are queries."""
    z = F.normalize(f, dim=1).view(ncls, per, -1); h = per // 2
    protos = F.normalize(z[:, :h].mean(1), dim=1); q = z[:, h:].reshape(-1, z.shape[-1])
    return F.cross_entropy(s * q @ protos.T, torch.arange(ncls).repeat_interleave(per - h))

def synth_batch():
    c = np.random.choice(SNC, cfg["synth_cls"], replace=False)
    i = (c[:, None] * SPER + np.stack([np.random.choice(SPER, cfg["synth_per"], replace=False) for _ in c])).ravel()
    return augment(to_t(SX[i]), cfg["aug"], cfg["flip"])

def supcon(z, y, T):
    z = F.normalize(z, dim=1); s = z @ z.T / T
    eye = torch.eye(len(z), dtype=torch.bool); s = s.masked_fill(eye, -1e9)
    pos = (y[:, None] == y[None, :]) & ~eye
    lp = s - torch.logsumexp(s, 1, keepdim=True)
    return -(lp * pos).sum(1).div(pos.sum(1).clamp(min=1)).mean()

@torch.no_grad()
def evaluate():
    net.eval(); proj.eval()
    acc = (logits(proj(feats(net, Xte))).argmax(1).numpy() == Yte).mean()
    net.train(); proj.train(); return acc

net.train(); proj.train(); t0 = time.time(); N = len(X)
for st in range(steps):
    b = np.random.randint(0, N, BS); y = torch.from_numpy(Y[b]).long(); x = to_t(X[b])
    if cfg["supcon"] > 0:
        x2 = torch.cat([augment(x, cfg["aug"], cfg["flip"]), augment(x, cfg["aug"], cfg["flip"])]); y2 = torch.cat([y, y])
        f = net(x2); loss = F.cross_entropy(logits(proj(f)), y2, label_smoothing=cfg["ls"])
        loss = loss + cfg["supcon"] * supcon(cproj(f), y2, cfg["temp"])
    else:
        if cfg["real"]:
            f = net(augment(x, cfg["aug"], cfg["flip"], cfg["thick"])); loss = F.cross_entropy(logits(proj(f)), y, label_smoothing=cfg["ls"])
        else: loss = torch.zeros(())
        if cfg["inst_w"] > 0:   # instance discrimination: two views of the same real drawing are a 'category'
            xi = to_t(X[np.random.randint(0, N, cfg["inst_n"])]); xv = torch.stack([augment(xi, 1.3 * cfg["aug"], cfg["flip"]), augment(xi, 1.3 * cfg["aug"], cfg["flip"])], 1).flatten(0, 1)
            loss = loss + cfg["inst_w"] * proto_loss(net(xv), cfg["inst_n"], 2, cfg["proto_s"])
        if SX is not None:
            loss = loss + cfg["synth_w"] * proto_loss(net(synth_batch()), cfg["synth_cls"], cfg["synth_per"], cfg["proto_s"])
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if st % 500 == 0 or st == steps - 1:
        msg = f"step {st}/{steps} loss {loss.item():.3f} {time.time()-t0:.0f}s"
        if st % 2000 == 0 or st == steps - 1: msg += f" base-acc {evaluate():.3f}"
        print(msg, flush=True)
net.eval()
for p in net.parameters(): p.requires_grad_(False)
norm = base_norm(net)
os.makedirs(f"{W}/weights", exist_ok=True)
save_net(net, cfg, f"{W}/weights/{cfg['name']}.pt", norm)
print("saved", cfg["name"], f"{time.time()-t0:.0f}s", flush=True)
