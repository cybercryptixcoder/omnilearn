"""'Ceiling': one MLP (256 hidden, dropout 0.2, Adam 1e-3 wd 1e-4, 3000 steps, batch 256; same as long_run.py 'big')
trained on ALL training rows of the first T lessons, tested on their test rows. Lessons built exactly like
shared/bench.py (seed 0; lookalike grouping always computed with base v1 features so every base gets the SAME lessons).
Usage: python3 ceiling_v2.py FEATS(base_v1|path.pt) OUT.json"""
import json, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(int(__import__("os").environ.get("THREADS", 2)))
D = "/mnt/project-files/cl-poc"; NTR, NTE, P = 1200, 300, 5
allc = json.load(open(f"{D}/data/split.json"))["tasks"]
Cv = torch.load(f"{D}/data/task_feats.pt"); nv = torch.load(f"{D}/weights/feat_norm.pt")
fv1 = lambda c: (Cv[c] - nv["mean"]) / nv["std"]
if sys.argv[1] == "base_v1": feat = fv1
else: C = torch.load(sys.argv[1]); feat = lambda c: C[c]
def lessons(kind, seed=0):
    rng = np.random.RandomState(seed); pool = [allc[i] for i in rng.permutation(len(allc))][: 60 * P]
    if kind == "random": return [pool[i * P:(i + 1) * P] for i in range(60)]
    M = torch.stack([fv1(c)[:NTR].mean(0) for c in pool]); M = M / M.norm(dim=1, keepdim=True)
    left, groups = list(range(len(pool))), []
    while left:
        x = left[0]; rest = sorted(left[1:], key=lambda j: -(M[x] @ M[j]).item())[: P - 1]
        g = [x] + rest; groups.append([pool[j] for j in g]); left = [j for j in left if j not in g]
    return [groups[i] for i in rng.permutation(len(groups))]
out = {}
for kind in ("lookalike", "random"):
    cats = [c for g in lessons(kind) for c in g]
    for T in (10, 30, 60):
        torch.manual_seed(0); hi = T * P; t0 = time.time()
        Xb = torch.cat([feat(c)[:NTR].float() for c in cats[:hi]]); Yb = torch.arange(hi).repeat_interleave(NTR)
        Xe = torch.cat([feat(c)[NTR:NTR + NTE].float() for c in cats[:hi]]); Ye = torch.arange(hi).repeat_interleave(NTE)
        net = nn.Sequential(nn.Linear(Xb.shape[1], 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, hi))
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); net.train()
        for _ in range(3000):
            b = torch.randint(len(Xb), (256,)); loss = F.cross_entropy(net(Xb[b]), Yb[b]); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): acc = (net(Xe).argmax(1) == Ye).float().mean().item()
        out[f"{kind}_L{T}"] = acc; print(kind, T, round(acc, 4), f"{time.time()-t0:.0f}s", flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
