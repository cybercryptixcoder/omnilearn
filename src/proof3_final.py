"""Proof 3 on the final system: four very different skills one after another (handwritten digits -> clothing photos ->
doodles -> spoken digits as spectrograms), 10 categories each. Frozen base (base stream's v1_d30k_mlp, trained only on
45 base doodle categories), multi read-out (640 numbers), random features + closed-form ridge memory. No examples kept.
Usage: python3 proof3_final.py BASE_STATE.pt [D ...]"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import Base
st = sys.argv[1]; Ds = [int(x) for x in sys.argv[2:]] or [4096]
DATA = "/mnt/project-files/cl-poc"; split = json.load(open(f"{DATA}/data/split.json"))
b = Base(); b.load_state_dict(torch.load(st, map_location="cpu")); b.eval()
@torch.no_grad()
def multi(a):
    o = []
    for i in range(0, len(a), 2000):
        x = torch.tensor(a[i:i+2000], dtype=torch.float32).view(-1, 1, 28, 28) / 255
        h2 = F.relu(b.c2(F.max_pool2d(F.relu(b.c1(x)), 2))); h3 = F.relu(b.c3(F.max_pool2d(h2, 2))); h4 = F.relu(b.c4(h3))
        o.append(torch.cat([h4.mean((2, 3)), h4.amax((2, 3)), h3.mean((2, 3)), h3.amax((2, 3)), h2.mean((2, 3)), h2.amax((2, 3))], 1))
    return torch.cat(o)
Z = torch.cat([multi(np.load(f"{DATA}/data/quickdraw/{c.replace(' ', '_')}.npy")[:500]) for c in split["base"]]); m, s = Z.mean(0), Z.std(0) + 1e-3
d = np.load(f"{DATA}/data/skills/skills.npz"); Fz = (multi(d["x"]) - m) / s
y = torch.tensor(d["y"]); sk = torch.tensor(d["skill"]); te = torch.tensor(d["test"]); cls = sk * 10 + y
out = {}
for Dm in Ds:
    g = torch.Generator().manual_seed(0); P = torch.randn(Fz.shape[1], Dm, generator=g) / Fz.shape[1] ** 0.5; h = lambda X: torch.relu(X @ P)
    G = torch.zeros(Dm, Dm, dtype=torch.float64); C = torch.zeros(Dm, 40, dtype=torch.float64); rows = []
    for t in range(4):
        mm = (sk == t) & ~te
        for i in range(0, int(mm.sum()), 4000):
            H = h(Fz[mm][i:i+4000]).double(); G += H.T @ H; C.index_add_(1, cls[mm][i:i+4000], H.T)
        W = torch.linalg.solve(G + torch.eye(Dm, dtype=torch.float64), C[:, :(t + 1) * 10]).float()
        mt = te & (sk <= t); p = (h(Fz[mt]) @ W).argmax(1); ok = (p == cls[mt]).float(); Gs = cls[mt] // 10
        rows.append({"after": t + 1, "acc": round(ok.mean().item(), 4), "per_skill": [round(ok[Gs == q].mean().item(), 4) for q in range(t + 1)],
                     "skill_routing": round(((p // 10) == Gs).float().mean().item(), 4)})
    out[Dm] = rows; print(Dm, json.dumps(rows), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "proof3_final.json"), "w"), indent=1)
# ceiling (breaks the rules on purpose): one MLP trained on ALL four skills' training data at once, same features
if os.environ.get("CEILING"):
    torch.manual_seed(0); net = torch.nn.Sequential(torch.nn.Linear(Fz.shape[1], 1024), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(1024, 40))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); Xa, Ya = Fz[~te], cls[~te]
    for st_ in range(int(os.environ.get("CEILING"))):
        bb = torch.randint(len(Xa), (256,)); loss = F.cross_entropy(net(Xa[bb]), Ya[bb]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): ok = (net(Fz[te]).argmax(1) == cls[te]).float()
    print("ceiling MLP on all data", round(ok.mean().item(), 4), [round(ok[(cls[te] // 10) == q].mean().item(), 4) for q in range(4)])
