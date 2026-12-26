"""Frozen base v1 + closed-form ridge head on random features, but each lesson's drawings are added to the running
sums together with m augmented copies (random shift/scale/rotation, made at the moment the lesson arrives, then
thrown away), optionally with test-time augmentation. Same rules as the analytic head: 0 saved drawings, fixed-size
sums G (DxD) and Q (DxC). Usage: python3 aug_head.py --T 30 --m 4 --tta 0"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument("--T", type=int, default=30); ap.add_argument("--m", type=int, default=4)
ap.add_argument("--tta", type=int, default=0); ap.add_argument("--D", type=int, default=2048); ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--hflip", type=int, default=0)
args = ap.parse_args(); os.environ["THREADS"] = str(args.threads)
sys.path.insert(0, "/mnt/project-files/cl-poc/src"); sys.path.insert(0, "/mnt/project-files/omnilearn-night/mechanisms")
from common import Base, to_tensor
from bench import lessons, CHECK
from rawdata import load, augment
torch.set_num_threads(args.threads)
HERE = os.path.dirname(os.path.abspath(__file__))
L = lessons("lookalike"); cats = L.cats[: args.T * 5]; NC = len(cats); P = 5
norm = torch.load("/home/user/cl/feat_norm.pt"); MU, SD = norm["mean"].float(), norm["std"].float()
base = Base(); base.load_state_dict(torch.load("/mnt/project-files/cl-poc/weights/base.pt")); base.eval()
D0 = 128; Dr = args.D - D0; torch.manual_seed(1000)
R = torch.randn(D0, Dr, dtype=torch.float64) * (1.0 / D0 ** 0.5); bvec = torch.randn(Dr, dtype=torch.float64) * 0.5
def phi(f): f = f.double(); return torch.cat([f, torch.relu(f @ R + bvec)], 1)
torch.manual_seed(0)
@torch.no_grad()
def feats(x, aug=False, flip=False):
    out = []
    for i in range(0, len(x), 1024):
        b = x[i:i+1024]
        if flip: b = b.flip(3)
        if aug: b = augment(b)
        out.append((base(b) - MU) / SD)
    return torch.cat(out)
D = args.D; G = torch.zeros(D, D, dtype=torch.float64); Q = torch.zeros(D, NC, dtype=torch.float64)
lam = 100.0 * (1 + args.m + args.hflip)   # keep regularisation per drawing equal to the plain head (lambda 100 for 1 copy)
log = {"args": vars(args), "lam": lam, "steps": []}; TX, TY = [], []
for t in range(args.T):
    t0 = time.time(); lo, hi = t * P, (t + 1) * P
    raws = [load(c) for c in cats[lo:hi]]
    X = to_tensor(np.concatenate([r[:1200] for r in raws])); Y = F.one_hot(torch.arange(P).repeat_interleave(1200), P).double()
    TX.append(to_tensor(np.concatenate([r[1200:] for r in raws]))); TY.append(torch.arange(lo, hi).repeat_interleave(300))
    views = [feats(X)] + [feats(X, aug=True) for _ in range(args.m)] + ([feats(X, flip=True)] if args.hflip else [])
    for f in views:
        H = phi(f); G += H.T @ H; Q[:, lo:hi] += H.T @ Y
    rec = {"task": t + 1, "lesson_s": round(time.time() - t0, 1)}
    if (t + 1) in CHECK:
        Xt = torch.cat(TX); Yt = torch.cat(TY)
        W = torch.cholesky_solve(Q[:, :hi], torch.linalg.cholesky(G + lam * torch.eye(D, dtype=torch.float64)))
        S = phi(feats(Xt)) @ W; rec["acc"] = (S.argmax(1) == Yt).double().mean().item()
        if args.tta:
            torch.manual_seed(1)
            for _ in range(args.tta): S = S + phi(feats(Xt, aug=True)) @ W
            rec["acc_tta"] = (S.argmax(1) == Yt).double().mean().item()
    print(json.dumps(rec), flush=True); log["steps"].append(rec)
    json.dump(log, open(os.path.join(HERE, f"results_aughead_m{args.m}_tta{args.tta}_T{args.T}.json"), "w"), indent=1)
