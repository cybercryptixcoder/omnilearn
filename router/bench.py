"""omnilearn night: shared benchmark. Every stream scores its learner with THIS script so numbers compare.

Protocol (fixed): frozen base v1 features (128 numbers per drawing, normalised), 300 Quick, Draw! lesson categories
(never in the base's 45), 60 lessons x 5 categories, seed 0, groupings 'lookalike' and 'random' (same as
omnilearn/src/long_run.py). Per category: rows 0-1199 train, 1200-1499 test. A lesson's training rows are handed
to learn() ONCE; afterwards the learner may keep only what its memory_report() declares (saved rows and/or
fixed-size summaries). Score = accuracy on test rows of every category taught so far, after lessons 1,5,10,20,30,40,50,60.

Learner interface (a module with make(n_classes_total, dim) -> object):
    learn(X, Y, lesson)   X: (n,dim) float tensor, Y: (n,) global class ids, lesson: int (0-based)
    predict(X) -> (n,) global class ids, among classes taught so far
    route(X)   -> (n,) lesson ids                          [optional; reported as router accuracy]
    memory_report() -> dict(saved_rows=int, summary_floats=int, params=int)   [what it keeps after each lesson]
Usage:
    python3 bench.py path/to/my_learner.py [--groups lookalike|random|both] [--feats base_v1|path.pt] [--quick]
--quick: 20 lessons only. --feats lets the base stream score a new base: a .pt dict {category: (1500,dim) tensor}
already normalised. Writes results/<learner>_<groups>_<feats>.json next to the learner and prints a table.
"""
import argparse, importlib.util, json, os, sys, time
import numpy as np, torch
D = "/mnt/project-files/cl-poc"  # router stream ran this with a local copy of the data
ap = argparse.ArgumentParser(); ap.add_argument("learner"); ap.add_argument("--groups", default="both")
ap.add_argument("--feats", default="base_v1"); ap.add_argument("--quick", action="store_true"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
NTR, NTE, T, P = 1200, 300, (20 if a.quick else 60), 5
CHECK = [c for c in (1, 5, 10, 20, 30, 40, 50, 60) if c <= T]
split = json.load(open(f"{D}/data/split.json")); allc = split["tasks"]
if a.feats == "base_v1":
    C = torch.load(f"{D}/data/task_feats.pt"); norm = torch.load(f"{D}/weights/feat_norm.pt")
    feat = lambda c: (C[c] - norm["mean"]) / norm["std"]
else:
    C = torch.load(a.feats); feat = lambda c: C[c]

def lessons(kind, seed):
    rng = np.random.RandomState(seed); pool = [allc[i] for i in rng.permutation(len(allc))][: 60 * P]
    if kind == "random": groups = [pool[i * P:(i + 1) * P] for i in range(60)]
    else:   # grouping always uses base_v1 features so every stream gets the SAME lessons
        Cv = torch.load(f"{D}/data/task_feats.pt"); nv = torch.load(f"{D}/weights/feat_norm.pt")
        M = torch.stack([((Cv[c] - nv["mean"]) / nv["std"])[:NTR].mean(0) for c in pool]); M = M / M.norm(dim=1, keepdim=True)
        left, groups = list(range(len(pool))), []
        while left:
            x = left[0]; rest = sorted(left[1:], key=lambda j: -(M[x] @ M[j]).item())[: P - 1]
            g = [x] + rest; groups.append([pool[j] for j in g]); left = [j for j in left if j not in g]
        groups = [groups[i] for i in rng.permutation(len(groups))]
    return groups

spec = importlib.util.spec_from_file_location("learner", a.learner); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
out = {}
for kind in (["lookalike", "random"] if a.groups == "both" else [a.groups]):
    torch.manual_seed(a.seed)
    groups = lessons(kind, a.seed)[:T]; cats = [c for g in groups for c in g]
    Xtr = [feat(c)[:NTR].float() for c in cats]; Xte = [feat(c)[NTR:NTR + NTE].float() for c in cats]
    L = mod.make(len(cats), Xtr[0].shape[1]); rows = []
    for t in range(T):
        lo, hi = t * P, (t + 1) * P
        X = torch.cat(Xtr[lo:hi]); Y = torch.arange(lo, hi).repeat_interleave(NTR)
        t0 = time.time(); L.learn(X, Y, t); dt = time.time() - t0
        if t + 1 in CHECK:
            Xe = torch.cat(Xte[:hi]); Ye = torch.arange(hi).repeat_interleave(NTE)
            with torch.no_grad():
                p = L.predict(Xe); ok = (p == Ye).float()
                r = {"lesson": t + 1, "acc": ok.mean().item(), "acc_first_lesson": ok[:P * NTE].mean().item(), "learn_s": dt}
                if hasattr(L, "route"): r["router_acc"] = (L.route(Xe) == Ye // P).float().mean().item()
            r.update(L.memory_report()); rows.append(r)
            print(kind, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    out[kind] = rows
name = os.path.splitext(os.path.basename(a.learner))[0]; feats = os.path.splitext(os.path.basename(a.feats))[0]
rd = os.path.join(os.path.dirname(os.path.abspath(a.learner)), "results"); os.makedirs(rd, exist_ok=True)
json.dump(out, open(os.path.join(rd, f"{name}_{a.groups}_{feats}{'_quick' if a.quick else ''}.json"), "w"), indent=1)
