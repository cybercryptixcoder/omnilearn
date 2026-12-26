"""Proof 3 with the final learner: four very different skills one after another (handwritten digits -> clothing photos
-> doodles -> spoken digits), 10 categories each, frozen base (default: v1_mlp_2m), per-category Gaussians + one frozen
expert per skill (mechanisms/statfuse.py, default settings). No examples kept. Also the rule-breaking ceiling: one
MLP trained on all four skills at once on the same features.
Usage: SF_NORM_PATH=<base norm> python3 proof3_statfuse.py BASE_STATE.pt NORM.pt"""
import sys, os, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "mechanisms"))
from common import Base, features
import statfuse
st, normp = sys.argv[1], sys.argv[2]; os.environ["SF_NORM_PATH"] = normp; torch.manual_seed(0); torch.set_flush_denormal(True)
if st.endswith("res_mlp.pt"):  # base stream's residual net file (dict cfg/state/norm)
    sys.path.insert(0, "/mnt/project-files/omnilearn-night/base/src"); import lib
    b, _cfg, _n = lib.load_net(st)
else:
    b = Base(); b.load_state_dict(torch.load(st, map_location="cpu")); b.eval()
nm = torch.load(normp)
d = np.load("/mnt/project-files/cl-poc/data/skills/skills.npz"); Fz = (features(b, d["x"]) - nm["mean"]) / nm["std"]
y = torch.tensor(d["y"]); sk = torch.tensor(d["skill"]); te = torch.tensor(d["test"]); cls = sk * 10 + y
L = statfuse.make(40, Fz.shape[1]); rows = []
for t in range(4):
    m = (sk == t) & ~te; L.learn(Fz[m], cls[m], t)
    mt = te & (sk <= t); p = L.predict(Fz[mt]); p = p.argmax(1) if p.dim() == 2 else p; ok = (p == cls[mt]).float(); g = cls[mt] // 10
    rows.append({"after": t + 1, "acc": round(ok.mean().item() * 100, 1), "per_skill": [round(ok[g == q].mean().item() * 100, 1) for q in range(t + 1)]})
    print(rows[-1], flush=True)
net = nn.Sequential(nn.Linear(Fz.shape[1], 1024), nn.ReLU(), nn.Dropout(0.2), nn.Linear(1024, 40)); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
Xa, Ya = Fz[~te], cls[~te]
for s_ in range(8000):
    bb = torch.randint(len(Xa), (256,)); loss = F.cross_entropy(net(Xa[bb]), Ya[bb]); opt.zero_grad(); loss.backward(); opt.step()
net.eval()
with torch.no_grad(): ok = (net(Fz[te]).argmax(1) == cls[te]).float()
ceil = {"acc": round(ok.mean().item() * 100, 1), "per_skill": [round(ok[(cls[te] // 10) == q].mean().item() * 100, 1) for q in range(4)]}
print("ceiling", ceil)
json.dump({"statfuse": rows, "ceiling": ceil}, open(os.path.join(HERE, "..", "results", os.environ.get("OUT", "proof3_statfuse.json")), "w"), indent=1)
