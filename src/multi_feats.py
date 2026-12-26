"""Multi read-out (mean+max of the base's last three layers, 640 numbers) for any v1-layout base.
Normalised with statistics from the 45 base categories only. Writes {cat: (1500,640) float16}."""
import sys, json, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/user/omnilearn/src"); from common import Base
st, out = sys.argv[1], sys.argv[2]; torch.set_num_threads(4)
D = "/mnt/project-files/cl-poc"; split = json.load(open(f"{D}/data/split.json"))
b = Base(); b.load_state_dict(torch.load(st, map_location="cpu")); b.eval()
load = lambda c, n: np.load(f"{D}/data/quickdraw/{c.replace(' ', '_')}.npy")[:n]
@torch.no_grad()
def multi(a):
    o = []
    for i in range(0, len(a), 1500):
        x = torch.tensor(a[i:i+1500], dtype=torch.float32).view(-1, 1, 28, 28) / 255
        h2 = F.relu(b.c2(F.max_pool2d(F.relu(b.c1(x)), 2))); h3 = F.relu(b.c3(F.max_pool2d(h2, 2))); h4 = F.relu(b.c4(h3))
        o.append(torch.cat([h4.mean((2, 3)), h4.amax((2, 3)), h3.mean((2, 3)), h3.amax((2, 3)), h2.mean((2, 3)), h2.amax((2, 3))], 1))
    return torch.cat(o)
Z = torch.cat([multi(load(c, 500)) for c in split["base"]]); m, s = Z.mean(0), Z.std(0) + 1e-3
torch.save({c: ((multi(load(c, 1500)) - m) / s).half() for c in split["tasks"]}, out); torch.save({"mean": m, "std": s}, out.replace(".pt", "_norm.pt")); print("ok")
