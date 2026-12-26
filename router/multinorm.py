"""Saves the multi read-out normalisation {mean,std} (from the 45 base categories), per base, so features can be
un-normalised (needed by the mechanisms stream's square-root Gaussians). Same computation as featx.py."""
import json, os, sys, numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(2); sys.path.insert(0, "/mnt/project-files/cl-poc/src")
from common import Base
SRC = "/mnt/project-files/cl-poc"; split = json.load(open("/home/user/work/data/split.json"))
for tag, w in (("v1", "base.pt"), ("v1b", "v1b.pt"), ("v2m", "v2m.pt")):
    b = Base(); b.load_state_dict(torch.load(f"/home/user/work/weights/{w}")); b.eval()
    with torch.no_grad():
        Z = []
        for c in split["base"]:
            x = torch.tensor(np.load(f"{SRC}/data/quickdraw/{c.replace(' ', '_')}.npy")[:500], dtype=torch.float32).view(-1, 1, 28, 28) / 255.0
            h1 = F.relu(b.c1(x)); p1 = F.max_pool2d(h1, 2); h2 = F.relu(b.c2(p1)); p2 = F.max_pool2d(h2, 2); h3 = F.relu(b.c3(p2)); h4 = F.relu(b.c4(h3))
            Z.append(torch.cat([h4.mean((2, 3)), h4.amax((2, 3)), h3.mean((2, 3)), h3.amax((2, 3)), h2.mean((2, 3)), h2.amax((2, 3))], 1))
        Z = torch.cat(Z)
    torch.save({"mean": Z.mean(0), "std": Z.std(0) + 1e-3}, f"/home/user/work/weights/norm_multi_{tag}.pt"); print(tag)
