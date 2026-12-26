"""Which numbers to take out of a trained base? Same weights, different read-outs:
  gap4      global average of the last conv layer (what v1 uses)
  p2x2      last conv layer averaged over 2x2 regions (keeps rough layout)
  gap34     global averages of the last two conv layers
  p2x2_g3   p2x2 + global average of layer 3
Usage: python3 featvar.py v1|weights.pt  -> feats/<tag>_<variant>.pt and screen results
"""
import sys, os, json, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from lib import *
from evalbase import metrics

def v1_maps(net, x):
    x = F.max_pool2d(F.relu(net.c1(x)), 2); x = F.max_pool2d(F.relu(net.c2(x)), 2)
    a3 = F.relu(net.c3(x)); a4 = F.relu(net.c4(a3)); return a3, a4

def res_maps(net, x):
    mods = list(net.body); outs = []
    for m in mods:
        x = m(x)
        if isinstance(m, Block): outs.append(x)
    return outs[-2], outs[-1]

def readouts(a3, a4):
    g3, g4 = a3.mean((2, 3)), a4.mean((2, 3))
    p = F.adaptive_avg_pool2d(a4, 2).flatten(1)
    return {"gap4": g4, "p2x2": p, "gap34": torch.cat([g3, g4], 1), "p2x2_g3": torch.cat([p, g3], 1)}

if __name__ == "__main__":
    src = sys.argv[1]
    if src == "v1":
        net = V1(); sd = torch.load(f"{SHARED}/../../w/weights/base.pt") if False else torch.load("/home/user/w/weights/base.pt")
        net.load_state_dict(sd); maps = v1_maps; tag = "v1"
    else:
        net, cfg, _ = load_net(src); tag = os.path.splitext(os.path.basename(src))[0]
        maps = v1_maps if cfg["arch"] == "v1" else res_maps
    net.eval()
    @torch.no_grad()
    def run(a):
        out = {}
        for i in range(0, len(a), 1024):
            r = readouts(*maps(net, to_t(a[i:i + 1024])))
            for k, v in r.items(): out.setdefault(k, []).append(v)
        return {k: torch.cat(v) for k, v in out.items()}
    # normalisation on base categories
    B = [run(load_base_cat(c, 500, big=False)) for c in BASE_CATS]
    norm = {k: (torch.cat([b[k] for b in B]).mean(0), torch.cat([b[k] for b in B]).std(0) + 1e-3) for k in B[0]}
    C = {k: {} for k in norm}
    for c in TASK_CATS:
        r = run(load_task(c))
        for k in r: C[k][c] = (r[k] - norm[k][0]) / norm[k][1]
    for k in C:
        if k == "gap4" and src == "v1": continue
        t = f"{tag}_{k}"; torch.save({c: v.half() for c, v in C[k].items()}, f"{W}/feats/{t}.pt")
        m = metrics(C[k]); m["tag"] = t; m["dim"] = next(iter(C[k].values())).shape[1]
        json.dump(m, open(f"{W}/night/results/screen_{t}.json", "w"), indent=1)
        print(json.dumps({a: (round(b, 4) if isinstance(b, float) else b) for a, b in m.items()}), flush=True)
