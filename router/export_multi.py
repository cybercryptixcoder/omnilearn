"""Writes js/multi_<tag>.json for the browser: base weights (float16), 640-number read-out normalisation (float32),
and 4 check drawings with their PyTorch read-outs. Usage: BASEW=... TAG=v1b python3 export_multi.py"""
import base64, json, os, sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/mnt/project-files/cl-poc/src")
from common import Base
SRC = "/mnt/project-files/cl-poc"; tag = os.environ.get("TAG", "v1")
base = Base(); base.load_state_dict(torch.load(os.environ.get("BASEW", "/home/user/work/weights/base.pt"))); base.eval()
split = json.load(open("/home/user/work/data/split.json"))
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
@torch.no_grad()
def multi(x):
    h1 = F.relu(base.c1(x)); p1 = F.max_pool2d(h1, 2); h2 = F.relu(base.c2(p1)); p2 = F.max_pool2d(h2, 2)
    h3 = F.relu(base.c3(p2)); h4 = F.relu(base.c4(h3))
    return torch.cat([h4.mean((2, 3)), h4.amax((2, 3)), h3.mean((2, 3)), h3.amax((2, 3)), h2.mean((2, 3)), h2.amax((2, 3))], 1)
img = lambda a: torch.tensor(a, dtype=torch.float32).view(-1, 1, 28, 28) / 255.0
Z = torch.cat([multi(img(np.load(f"{SRC}/data/quickdraw/{c.replace(' ', '_')}.npy")[:500])) for c in split["base"]])
m, s = Z.mean(0), Z.std(0) + 1e-3
# weights rounded to float16 exactly as the browser will use them
for p in base.parameters(): p.data = p.data.half().float()
chk = img(np.stack([np.load(f"{SRC}/data/quickdraw/{c.replace(' ', '_')}.npy")[1300] for c in split["tasks"][:4]]))
exp = (multi(chk) - m) / s
out = {"name": f"multi_{tag}", "layout": "v1 (c1,pool,c2,pool,c3,c4; 3x3 pad 1, ReLU)",
       "readout": "[mean(c4),max(c4),mean(c3),max(c3),mean(c2 before pool),max(c2 before pool)] after ReLU, then (x-mean)/std",
       "dim": 640, "w": {k: {"shape": list(v.shape), "d": b64(v.numpy().astype(np.float16))} for k, v in base.state_dict().items()},
       "mean": b64(m.numpy().astype(np.float32)), "std": b64(s.numpy().astype(np.float32)),
       "check": {"img": b64(chk.view(4, 784).numpy().astype(np.float32)), "feats": b64(exp.numpy().astype(np.float32))}}
json.dump(out, open(f"js/multi_{tag}.json", "w")); print("ok", m.shape)
