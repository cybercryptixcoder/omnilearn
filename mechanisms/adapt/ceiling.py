"""True ceiling: fine-tune the WHOLE base v1 + a linear head end-to-end on ALL training drawings of the first T lessons
(breaks the continual rules on purpose; it is the upper bound for this network size).
Usage: python3 ceiling.py --T 30 --epochs 2 [--threads 1]     (resumes from ckpt_ceiling_T{T}.pt after each epoch)"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument("--T", type=int, default=30); ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--threads", type=int, default=1); ap.add_argument("--bs", type=int, default=256); ap.add_argument("--lr", type=float, default=2e-3)
args = ap.parse_args()
os.environ["THREADS"] = str(args.threads)
sys.path.insert(0, "/mnt/project-files/cl-poc/src"); sys.path.insert(0, "/mnt/project-files/omnilearn-night/mechanisms")
from common import Base, load_cat, to_tensor
from bench import lessons
torch.set_num_threads(args.threads)
HERE = os.path.dirname(os.path.abspath(__file__))
from rawdata import augment, raw_split
cats = lessons("lookalike").cats[: args.T * 5]
Xtr, Ytr, Xte, Yte = raw_split(cats)
torch.manual_seed(0); np.random.seed(0)
base = Base(); base.load_state_dict(torch.load("/mnt/project-files/cl-poc/weights/base.pt"))
head = nn.Linear(128, len(cats))
opt = torch.optim.AdamW(list(base.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
steps_per = len(Xtr) // args.bs
sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps_per)
ck = os.path.join(HERE, f"ckpt_ceiling_T{args.T}.pt"); ep0 = 0
if os.path.exists(ck):
    s = torch.load(ck); base.load_state_dict(s["base"]); head.load_state_dict(s["head"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"]); ep0 = s["ep"] + 1
@torch.no_grad()
def evaluate():
    base.eval(); head.eval(); pr = torch.cat([head(base(to_tensor(Xte[i:i+2048]))).argmax(1) for i in range(0, len(Xte), 2048)])
    return (pr == Yte).float().mean().item()
log = []
for ep in range(ep0, args.epochs):
    base.train(); head.train(); t = time.time(); perm = torch.randperm(len(Xtr))
    for j, i in enumerate(range(0, steps_per * args.bs, args.bs)):
        b = perm[i:i+args.bs]; x = augment(to_tensor(Xtr[b])); y = Ytr[b]
        loss = F.cross_entropy(head(base(x)), y); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if j % 100 == 0: print(f"ep {ep} step {j}/{steps_per} loss {loss.item():.3f} {time.time()-t:.0f}s", flush=True)
    acc = evaluate(); print(f"epoch {ep} test acc {acc:.4f} ({time.time()-t:.0f}s)", flush=True)
    torch.save({"base": base.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "ep": ep}, ck)
    log.append({"epoch": ep, "test_acc": acc, "secs": time.time() - t})
    json.dump({"T": args.T, "classes": len(cats), "epochs": args.epochs, "per_epoch": log, "final_acc": acc},
              open(os.path.join(HERE, f"results_ceiling_T{args.T}.json"), "w"), indent=1)
