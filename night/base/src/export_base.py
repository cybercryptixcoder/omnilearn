"""Export a trained base for the browser, in the same format demo/model.js makeBase() reads:
{"arch":"v1","dim":128,"w":{"c1.weight":{"shape":[..],"d":base64 float16}, ...},"mean":b64 f32,"std":b64 f32,
 "check":{"img":b64 uint8 3x784,"feat":[[...]...]}}   (check = 3 drawings and their normalised features from PyTorch)
Usage: python3 export_base.py weights/NAME.pt out_dir
"""
import sys, os, json, base64, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from lib import *
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
net, cfg, norm = load_net(src); name = os.path.splitext(os.path.basename(src))[0]
assert cfg["arch"] == "v1", "only the v1 layout is drop-in for demo/model.js"
sd = {k: v.numpy().astype(np.float16) for k, v in net.state_dict().items()}
# check vector computed with the float16-rounded weights, as the browser will see them
net16 = V1(); net16.load_state_dict({k: torch.from_numpy(v.astype(np.float32)) for k, v in sd.items()}); net16.eval()
imgs = load_task("cat")[1400:1403]
f = ((feats(net16, imgs) - norm["mean"]) / norm["std"]).numpy()
d = {"name": name, "arch": "v1", "dim": 128, "w": {k: {"shape": list(v.shape), "d": b64(v)} for k, v in sd.items()},
     "mean": b64(norm["mean"].numpy().astype(np.float32)), "std": b64(norm["std"].numpy().astype(np.float32)),
     "check": {"img": b64(imgs.astype(np.uint8)), "feat": np.round(f, 5).tolist()}}
p = os.path.join(out, f"base_{name}.json"); json.dump(d, open(p, "w"))
print(p, os.path.getsize(p) // 1024, "KB")
