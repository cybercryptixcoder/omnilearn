"""Features of all 300 lesson categories (all 1500 rows) through frozen base v2, normalised with mean/std measured
on base-category drawings only (rows 0-499 of each of the 45 base categories, as cl-poc feat_norm.py did).
Saves {category: (1500,256) float32} to /home/user/basev2/task_feats_v2.pt and the norm to feat_norm_v2.pt.
Resumable (partial file every 25 categories). Usage: python3 feats_v2.py [weights.pt] [TAG]
TAG suffixes the output names (task_feats_v2TAG.pt, feat_norm_v2TAG.pt)."""
import json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v2 import load_base_v2
torch.set_num_threads(2)
W = "/home/user/basev2"; WT = sys.argv[1] if len(sys.argv) > 1 else f"{W}/base_v2.pt"; TAG = sys.argv[2] if len(sys.argv) > 2 else ""
sp = json.load(open("/mnt/project-files/cl-poc/data/split.json"))
base = load_base_v2(WT); tt = lambda a: torch.tensor(a, dtype=torch.float32).view(-1, 1, 28, 28) / 255.0
@torch.inference_mode()
def feats(a): return torch.cat([base(tt(a[i:i + 750])) for i in range(0, len(a), 750)])
NP = f"{W}/feat_norm_v2{TAG}.pt"
if not os.path.exists(NP):
    Fb = torch.cat([feats(np.load(f"{W}/raw/{c.replace(' ', '_')}.npy")[:500]) for c in sp["base"]])
    torch.save({"mean": Fb.mean(0), "std": Fb.std(0) + 1e-3}, NP); print("norm from", Fb.shape, flush=True)
norm = torch.load(NP); PART = f"{W}/task_feats_v2{TAG}.partial.pt"
out = torch.load(PART) if os.path.exists(PART) else {}
t0 = time.time()
for i, c in enumerate(sp["tasks"]):
    if c in out: continue
    a = np.load(f"/mnt/project-files/cl-poc/data/quickdraw/{c.replace(' ', '_')}.npy"); assert a.shape == (1500, 784), (c, a.shape)
    out[c] = ((feats(a) - norm["mean"]) / norm["std"]).float().clone()
    if len(out) % 25 == 0:
        torch.save(out, PART + ".tmp"); os.replace(PART + ".tmp", PART); print(len(out), f"{time.time()-t0:.0f}s", flush=True)
torch.save(out, f"{W}/task_feats_v2{TAG}.pt"); print("saved", len(out), f"{time.time()-t0:.0f}s")
