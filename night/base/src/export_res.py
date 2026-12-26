"""Export a residual base in the integrator's graph format (integrator/export_graph.py; engine.js makeGraphBase):
{"name","dim","ops","w","mean","std","check":{img,feat}}. Usage: python3 export_res.py weights/NAME.pt out_dir"""
import sys, os, json, base64, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, "/mnt/project-files/omnilearn-night/integrator")
from lib import *
from export_graph import export_graph
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
net, cfg, norm = load_net(src); name = os.path.splitext(os.path.basename(src))[0]
g = export_graph(net)
imgs = load_task("cat")[1400:1403]
f = ((feats(net, imgs) - norm["mean"]) / norm["std"]).numpy()
d = {"name": name, "dim": int(f.shape[1]), "cfg": cfg, **g, "mean": b64(norm["mean"].numpy().astype(np.float32)),
     "std": b64(norm["std"].numpy().astype(np.float32)), "check": {"img": b64(imgs.astype(np.uint8)), "feat": np.round(f, 5).tolist()}}
p = os.path.join(out, f"base_{name}.json"); json.dump(d, open(p, "w")); print(p, os.path.getsize(p) // 1024, "KB", len(g["ops"]), "ops")
