"""Gaussians + experts on a base, with (a) Gaussians/experts fitted on the lesson's drawings plus varied copies,
(b) answers averaged over varied copies of the test drawing, (c) a grid of mixing rules. Validation rows unless 'test'.
Usage: THREADS=4 SF_NORM_PATH=... python3 augx.py aug_file.pt tag [val|test] [seed] [kind]"""
import sys, json, itertools, torch, torch.nn.functional as F
import bench, statfuse as SF
fp, tag = sys.argv[1], sys.argv[2]; split = sys.argv[3] if len(sys.argv) > 3 else "val"
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0; kind = sys.argv[5] if len(sys.argv) > 5 else "lookalike"
C = torch.load(fp); L = bench.lessons(kind, seed=seed); A1 = next(iter(C.values())).shape[0]
tr_rows = slice(0, 1100) if split == "val" else slice(0, 1200); te_rows = slice(1100, 1200) if split == "val" else slice(1200, 1500)
res = []
for train_aug in (False, True):
    m = SF.StatFuse(300, 128, r=16, alpha=0.2, w_r=0.0, w_e=1.0, seed=seed)
    for t in range(60):
        lo, hi = 5 * t, 5 * t + 5
        if train_aug: X = torch.cat([C[L.cats[c]][:, tr_rows].float().flatten(0, 1) for c in range(lo, hi)])
        else: X = torch.cat([C[L.cats[c]][0, tr_rows].float() for c in range(lo, hi)])
        n = len(X) // 5; m.learn(X, torch.arange(lo, hi).repeat_interleave(n), t)
        if t + 1 not in (10, 30, 60): continue
        Y = torch.arange(hi).repeat_interleave(te_rows.stop - te_rows.start)
        acc = lambda s: round((s.argmax(1) == Y).float().mean().item() * 100, 2)
        G, E = [], []
        with torch.no_grad():
            m._chol = None
            for a in range(A1):
                Xt = torch.cat([C[L.cats[c]][a, te_rows].float() for c in range(hi)])
                G.append(F.log_softmax(m._gauss(Xt), 1)); E.append(m._expert(Xt))
        les = torch.arange(hi) // 5
        def lesson_lse(g):  # log P(lesson) from the Gaussians, spread back to each category of that lesson
            l = torch.stack([torch.logsumexp(g[:, les == j], 1) for j in range(t + 1)], 1); return l[:, les]
        for tta in (1, A1):
            g = torch.stack(G[:tta]).mean(0); e = torch.stack(E[:tta]).mean(0)
            r = {"train_aug": train_aug, "tta": tta, "lesson": t + 1, "gauss16": acc(g), "default(0.5g+2e)": acc(0.5 * g + 2 * e)}
            grid = {}
            for a_, b_, c_ in itertools.product((0.25, 0.5, 1), (0.5, 1, 2, 4), (0, 0.5, 1)):
                grid[f"g{a_}_e{b_}_l{c_}"] = acc(a_ * g + b_ * e + c_ * lesson_lse(g))
            r["grid"] = grid; r["best"] = max(grid.items(), key=lambda kv: kv[1])
            res.append(r); print(tag, split, json.dumps({k: v for k, v in r.items() if k != "grid"}), flush=True)
json.dump(res, open(f"results/augx_{tag}_{split}_s{seed}_{kind}.json", "w"), indent=1)
