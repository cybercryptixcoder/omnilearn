"""Train base v2 on the 45 base categories only. Wall-clock budgeted schedule (warmup + cosine over BUDGET seconds),
checkpoint every 100 steps; rerun the same command to resume. Usage: python3 train_v2.py BUDGET_SECONDS [TAG]
TAG (optional) suffixes every output file so several runs can coexist, e.g. TAG=_long."""
import json, math, os, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v2 import BaseV2
torch.set_num_threads(2); torch.manual_seed(0); np.random.seed(0)
BUDGET = float(sys.argv[1]); TAG = sys.argv[2] if len(sys.argv) > 2 else ""; W = "/home/user/basev2"; CK = f"{W}/ckpt{TAG}.pt"; RAW = f"{W}/raw"
cats = json.load(open("/mnt/project-files/cl-poc/data/split.json"))["base"]
NTRAIN, NTEST = 28000, 2000          # rows 0-27999 train, 28000-29999 held-out test
X = torch.from_numpy(np.stack([np.load(f"{RAW}/{c.replace(' ', '_')}.npy") for c in cats]))   # (45,30000,784) uint8
Xtr, Xte = X[:, :NTRAIN].reshape(-1, 784), X[:, NTRAIN:NTRAIN + NTEST].reshape(-1, 784)
Ytr = torch.arange(45).repeat_interleave(NTRAIN); Yte = torch.arange(45).repeat_interleave(NTEST)
del X
tt = lambda a: a.float().view(-1, 1, 28, 28) / 255.0

def augment(x):  # random rotation (+-0.25 rad), scale (+-20%), shift (+-15%) as in cl-poc train_base.py, a bit stronger
    B = x.shape[0]; ang = (torch.rand(B) - .5) * 0.5; sc = 1 + (torch.rand(B) - .5) * 0.4
    t = (torch.rand(B, 2) - .5) * 0.3
    th = torch.stack([torch.stack([sc * torch.cos(ang), -sc * torch.sin(ang), t[:, 0]], 1),
                      torch.stack([sc * torch.sin(ang), sc * torch.cos(ang), t[:, 1]], 1)], 1)
    return F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False)

base = BaseV2(); head = nn.Linear(base.dim, 45)
params = list(base.parameters()) + list(head.parameters())
decay = [p for p in params if p.ndim > 1]; nodecay = [p for p in params if p.ndim <= 1]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": nodecay, "weight_decay": 0}], lr=3e-3)
PEAK, BS, step, used = 3e-3, 256, 0, 0.0
if os.path.exists(CK):
    ck = torch.load(CK); base.load_state_dict(ck["base"]); head.load_state_dict(ck["head"]); opt.load_state_dict(ck["opt"])
    step, used = ck["step"], ck["used"]; torch.set_rng_state(ck["rng"]); print("resumed at step", step, "used", used, flush=True)

@torch.no_grad()
def evaluate(n=None):
    base.eval(); head.eval(); idx = torch.arange(len(Xte)) if n is None else torch.randperm(len(Xte), generator=torch.Generator().manual_seed(1))[:n]
    ok = 0
    for i in range(0, len(idx), 2048):
        b = idx[i:i + 2048]; ok += (head(base(tt(Xte[b]))).argmax(1) == Yte[b]).sum().item()
    base.train(); head.train(); return ok / len(idx)

def lr_at(f): return PEAK * (f / 0.04 if f < 0.04 else 0.5 * (1 + math.cos(math.pi * (f - 0.04) / 0.96)))
log = open(f"{W}/train{TAG}.log", "a"); base.train(); head.train(); t0 = time.time() - used
while True:
    used = time.time() - t0; f = used / BUDGET
    if f >= 1: break
    for g in opt.param_groups: g["lr"] = lr_at(f)
    b = torch.randint(0, len(Xtr), (BS,)); x = augment(tt(Xtr[b])); y = Ytr[b]
    loss = F.cross_entropy(head(base(x)), y, label_smoothing=0.1)
    opt.zero_grad(); loss.backward(); opt.step(); step += 1
    if step % 100 == 0:
        msg = f"step {step} t {used:.0f}s lr {lr_at(f):.2e} loss {loss.item():.3f} img/s {step*BS/max(used,1):.0f}"
        if step % 500 == 0: msg += f" val(4500) {evaluate(4500):.4f}"
        print(msg, flush=True); log.write(msg + "\n"); log.flush()
        torch.save({"base": base.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(), "step": step,
                    "used": time.time() - t0, "rng": torch.get_rng_state()}, CK + ".tmp"); os.replace(CK + ".tmp", CK)
acc = evaluate()
torch.save(base.state_dict(), f"{W}/base_v2{TAG}.pt"); torch.save(head.state_dict(), f"{W}/base_v2{TAG}_head.pt")
res = {"test_acc_45cat_rows28000_29999": acc, "steps": step, "images_seen": step * BS, "train_seconds": time.time() - t0,
       "params_base": sum(p.numel() for p in base.parameters())}
print(res, flush=True); log.write(json.dumps(res) + "\n")
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"train_result{TAG}.json"), "w"), indent=1)
