"""Test-row curves (every 5 lessons) for compact Gaussians + experts on a base, without and with varied copies
(learn from the lesson drawings + A varied copies; answer by averaging over the test drawing + A copies).
Mixing fixed from validation: score = wg*logP_gauss + we*logP_expert + wl*logP_gauss(lesson).
Usage: THREADS=2 SF_NORM_PATH=... python3 curves_aug.py aug_file.pt tag seed kind wg we wl"""
import sys, json, torch, torch.nn.functional as F
import bench, statfuse as SF
fp, tag, seed, kind = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
wg, we, wl = map(float, sys.argv[5:8])
C = torch.load(fp); L = bench.lessons(kind, seed=seed); A1 = next(iter(C.values())).shape[0]
AT = [1, 10, 20, 30, 40, 50, 60]
ms = {"plain": SF.StatFuse(300, 128, r=16, alpha=0.2, w_r=1.0, w_e=1.0, seed=seed),
      "copies": SF.StatFuse(300, 128, r=16, alpha=0.2, w_r=0.0, w_e=1.0, seed=seed)}
out = []
for t in range(60):
    lo, hi = 5 * t, 5 * t + 5
    X0 = torch.cat([C[L.cats[c]][0, :1200].float() for c in range(lo, hi)])
    XA = torch.cat([C[L.cats[c]][:, :1200].float().flatten(0, 1) for c in range(lo, hi)])
    ms["plain"].learn(X0, torch.arange(lo, hi).repeat_interleave(1200), t)
    ms["copies"].learn(XA, torch.arange(lo, hi).repeat_interleave(1200 * A1), t)
    if t + 1 not in AT: continue
    Y = torch.arange(hi).repeat_interleave(300); acc = lambda s: round((s.argmax(1) == Y).float().mean().item() * 100, 2)
    les = torch.arange(hi) // 5
    lse = lambda g: torch.stack([torch.logsumexp(g[:, les == j], 1) for j in range(t + 1)], 1)[:, les]
    rec = {"lesson": t + 1}
    with torch.no_grad():
        p = ms["plain"]; p._chol = None; X = torch.cat([C[L.cats[c]][0, 1200:].float() for c in range(hi)])
        g = F.log_softmax(p._gauss(X), 1); e = p._expert(X)
        rec["ridge"] = acc(p._ridge(X)); rec["gauss16+experts"] = acc(0.5 * g + 2 * e)
        q = ms["copies"]; q._chol = None; G, E = [], []
        for a in range(A1):
            Xa = torch.cat([C[L.cats[c]][a, 1200:].float() for c in range(hi)]); G.append(F.log_softmax(q._gauss(Xa), 1)); E.append(q._expert(Xa))
        g = torch.stack(G).mean(0); e = torch.stack(E).mean(0)
        rec["copies_gauss16"] = acc(g); rec["copies_gauss16+experts"] = acc(wg * g + we * e + wl * lse(g))
    out.append(rec); print(tag, seed, kind, json.dumps(rec), flush=True)
json.dump({"tag": tag, "seed": seed, "kind": kind, "w": [wg, we, wl], "steps": out}, open(f"results/curvesaug_{tag}_{kind}_s{seed}.json", "w"), indent=1)
