"""sqrt of the raw two-base multi read-out (1280 numbers), centred and projected onto its top-K principal directions.
Mean and directions come from the 45 base categories only. Writes data/feats_multi2_sqpca{K}.pt (float16)."""
import json, sys, numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(4); sys.path.insert(0, "/mnt/project-files/cl-poc/src")
from common import Base
SRC = "/mnt/project-files/cl-poc"; W = "/home/user/work/weights"; split = json.load(open("/home/user/work/data/split.json"))
def multi(b, x):
    h1 = F.relu(b.c1(x)); p1 = F.max_pool2d(h1, 2); h2 = F.relu(b.c2(p1)); p2 = F.max_pool2d(h2, 2); h3 = F.relu(b.c3(p2)); h4 = F.relu(b.c4(h3))
    return torch.cat([h4.mean((2, 3)), h4.amax((2, 3)), h3.mean((2, 3)), h3.amax((2, 3)), h2.mean((2, 3)), h2.amax((2, 3))], 1)
bases = []
for w in ("base.pt", "v1b.pt"):
    b = Base(); b.load_state_dict(torch.load(f"{W}/{w}")); b.eval(); bases.append(b)
with torch.no_grad():
    Z = torch.cat([torch.cat([multi(b, torch.tensor(np.load(f"{SRC}/data/quickdraw/{c.replace(' ', '_')}.npy")[:500], dtype=torch.float32).view(-1, 1, 28, 28) / 255.0) for b in bases], 1) for c in split["base"]])
Z = Z.clamp_min(0).sqrt(); m = Z.mean(0); ev, V = torch.linalg.eigh(torch.cov((Z - m).T))
n2 = torch.load(f"{W}/norm_multi2.pt"); FX = torch.load("/home/user/work/data/feats_multi2.pt")
for K in (128, 256):
    Vk = V[:, -K:].flip(1); sd = ev[-K:].flip(0).sqrt()
    out = {c: ((((FX[c].float() * n2["std"] + n2["mean"]).clamp_min(0).sqrt() - m) @ Vk) / sd).half() for c in FX}
    torch.save(out, f"/home/user/work/data/feats_multi2_sqpca{K}.pt"); print(K, "variance kept", (ev[-K:].sum() / ev.sum()).item())
