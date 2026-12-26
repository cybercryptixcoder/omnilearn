"""Base features of each lesson drawing plus A randomly varied copies (small rotation, scale, shift), from a frozen
base (v1 layout). Copies are only a way of using a lesson's drawings while they are present (training) or of looking
at a test drawing a few ways (answering); nothing extra is stored. Output {cat: (A+1, 1500, 128) float16}, normalised
with that base's base-category mean/std. Usage: THREADS=4 python3 aug_feats.py <state.pt> <norm.pt> <tag> [A] [strength]"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/mnt/project-files/cl-poc/src")
from common import Base
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
wp, npth, tag = sys.argv[1:4]; A = int(sys.argv[4]) if len(sys.argv) > 4 else 4; st = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
base = Base(); base.load_state_dict(torch.load(wp)); base.eval(); nm = torch.load(npth)
split = json.load(open("/home/user/cl/split.json")); g = torch.Generator().manual_seed(7)
def aug(x):
    B = x.shape[0]; ang = (torch.rand(B, generator=g) - .5) * 0.3 * st; sc = 1 + (torch.rand(B, generator=g) - .5) * 0.2 * st
    t = (torch.rand(B, 2, generator=g) - .5) * 0.16 * st
    th = torch.stack([torch.stack([sc * torch.cos(ang), -sc * torch.sin(ang), t[:, 0]], 1), torch.stack([sc * torch.sin(ang), sc * torch.cos(ang), t[:, 1]], 1)], 1)
    return F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False)
out = {}
with torch.no_grad():
    for i, c in enumerate(split["tasks"]):
        a = np.load(f"/mnt/project-files/cl-poc/data/quickdraw/{c.replace(' ', '_')}.npy")[:1500]
        x = torch.tensor(a, dtype=torch.float32).view(-1, 1, 28, 28) / 255.0
        fs = [base(x)] + [base(aug(x)) for _ in range(A)]
        out[c] = ((torch.stack(fs) - nm["mean"]) / nm["std"]).half()
        if i % 50 == 0: print(i, flush=True)
torch.save(out, f"/home/user/multi/aug_{tag}_A{A}_s{st}.pt"); print("done")
