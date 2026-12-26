"""Score a base on the 300 lesson categories it never saw.
Writes normalised features {cat: (1500,dim) float16} (input for shared/bench.py --feats) and prints:
  ncm_k20      300-way nearest class mean, means from 20 saved drawings/category (cosine, z-scored features)
  ncm_full     same, means from all 1200 training drawings
  route_*_k20  lesson routing by nearest class mean (k=20) -> that class's lesson, look-alike / random lessons
  within_*     accuracy inside the right lesson (5-way nearest mean, k=20): what an expert has to do
Usage: python3 evalbase.py weights/NAME.pt   (or 'v1' for the original base)
"""
import sys, json, time, os
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from lib import *

NTR, NTE, P = 1200, 300, 5

def lessons(kind, seed=0):  # identical to shared/bench.py
    allc = TASK_CATS
    rng = np.random.RandomState(seed); pool = [allc[i] for i in rng.permutation(len(allc))][: 60 * P]
    if kind == "random": return [pool[i * P:(i + 1) * P] for i in range(60)]
    Cv = torch.load(f"{SHARED}/data/task_feats.pt"); nv = torch.load(f"{SHARED}/weights/feat_norm.pt")
    M = torch.stack([((Cv[c] - nv["mean"]) / nv["std"])[:NTR].mean(0) for c in pool]); M = M / M.norm(dim=1, keepdim=True)
    left, groups = list(range(len(pool))), []
    while left:
        x = left[0]; rest = sorted(left[1:], key=lambda j: -(M[x] @ M[j]).item())[: P - 1]
        g = [x] + rest; groups.append([pool[j] for j in g]); left = [j for j in left if j not in g]
    return [groups[i] for i in rng.permutation(len(groups))]

def metrics(C):
    cats = TASK_CATS; rng = np.random.RandomState(0)
    Z = {c: torch.nn.functional.normalize(C[c].float(), dim=1) for c in cats}
    sel = {c: rng.choice(NTR, 20, replace=False) for c in cats}
    M20 = torch.nn.functional.normalize(torch.stack([Z[c][sel[c]].mean(0) for c in cats]), dim=1)
    Mfull = torch.nn.functional.normalize(torch.stack([Z[c][:NTR].mean(0) for c in cats]), dim=1)
    Xte = torch.cat([Z[c][NTR:NTR + NTE] for c in cats]); Y = torch.arange(len(cats)).repeat_interleave(NTE)
    p20 = (Xte @ M20.T).argmax(1); pf = (Xte @ Mfull.T).argmax(1)
    out = {"ncm_k20": (p20 == Y).float().mean().item(), "ncm_full": (pf == Y).float().mean().item()}
    ci = {c: i for i, c in enumerate(cats)}
    for kind in ("lookalike", "random"):
        G = lessons(kind); gof = torch.zeros(len(cats), dtype=torch.long)
        for gi, g in enumerate(G):
            for c in g: gof[ci[c]] = gi
        out[f"route_{kind}_k20"] = (gof[p20] == gof[Y]).float().mean().item()
        ok = []
        for g in G:
            idx = torch.tensor([ci[c] for c in g]); Xg = torch.cat([Z[c][NTR:NTR + NTE] for c in g])
            pg = (Xg @ M20[idx].T).argmax(1); ok.append((pg == torch.arange(5).repeat_interleave(NTE)).float())
        out[f"within_{kind}_k20"] = torch.cat(ok).mean().item()
    return out

if __name__ == "__main__":
    name = sys.argv[1]; t0 = time.time()
    if name == "v1":
        Craw = torch.load(f"{SHARED}/data/task_feats.pt"); nv = torch.load(f"{SHARED}/weights/feat_norm.pt")
        C = {c: (Craw[c] - nv["mean"]) / nv["std"] for c in TASK_CATS}; tag = "v1"
    else:
        net, cfg, norm = load_net(name); tag = os.path.splitext(os.path.basename(name))[0]
        C = {c: ((feats(net, load_task(c)) - norm["mean"]) / norm["std"]) for c in TASK_CATS}
    fp = f"{W}/feats/{tag}.pt"; os.makedirs(f"{W}/feats", exist_ok=True)
    torch.save({c: v.half() for c, v in C.items()}, fp)
    m = metrics(C); m["tag"] = tag; m["feat_s"] = round(time.time() - t0)
    os.makedirs(f"{W}/night/results", exist_ok=True)
    json.dump(m, open(f"{W}/night/results/screen_{tag}.json", "w"), indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}), flush=True)
