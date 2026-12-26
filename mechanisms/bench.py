"""Shared benchmark for the mechanisms stream.

Rebuilds exactly the same lessons as cl-poc/src/long_run.py (same seed, same grouping code),
so new mechanisms are comparable with the numbers already in RESULTS.md.

Everything runs on cached features of the frozen doodle base (128 numbers per drawing,
normalised with the base-category mean and spread).

    from bench import lessons
    L = lessons("lookalike")      # L.groups, L.Xtr[c], L.Xte[c], L.T, L.P
"""
import json, os
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("CL_DATA", "/home/user/cl")      # local copies of task_feats.pt, feat_norm.pt, split.json
POC = "/mnt/project-files/cl-poc"
NTR, NTE = 1200, 300
torch.set_num_threads(int(os.environ.get("THREADS", 4)))

_C = None
def _feats():
    global _C
    if _C is None:
        p = os.path.join(DATA, "task_feats.pt")
        if not os.path.exists(p): p = os.path.join(POC, "data", "task_feats.pt")
        _C = torch.load(p)
    return _C

class Lessons:
    pass

def lessons(kind="lookalike", seed=0, T=60, P=5):
    C = _feats()
    sp = os.path.join(DATA, "split.json")
    if not os.path.exists(sp): sp = os.path.join(POC, "data", "split.json")
    np_ = os.path.join(DATA, "feat_norm.pt")
    if not os.path.exists(np_): np_ = os.path.join(POC, "weights", "feat_norm.pt")
    allc = json.load(open(sp))["tasks"]; norm = torch.load(np_)
    f = lambda c: (C[c] - norm["mean"]) / norm["std"]
    rng = np.random.RandomState(seed)
    pool = [allc[i] for i in rng.permutation(len(allc))][: T * P]
    if kind == "random":
        groups = [pool[i * P:(i + 1) * P] for i in range(T)]
    else:
        M = torch.stack([f(c)[:NTR].mean(0) for c in pool]); M = M / M.norm(dim=1, keepdim=True)
        left, groups = list(range(len(pool))), []
        while left:
            a = left[0]; rest = sorted(left[1:], key=lambda j: -(M[a] @ M[j]).item())[: P - 1]
            g = [a] + rest; groups.append([pool[j] for j in g]); left = [j for j in left if j not in g]
        groups = [groups[i] for i in rng.permutation(len(groups))]
    cats = [c for g in groups for c in g]
    L = Lessons()
    L.kind, L.seed, L.T, L.P, L.groups, L.cats = kind, seed, T, P, groups, cats
    L.Xtr = [f(c)[:NTR].float() for c in cats]
    L.Xte = [f(c)[NTR:NTR + NTE].float() for c in cats]
    L.rng = rng  # continues the same random stream long_run.py uses for picking saved drawings
    return L

def lesson_data(L, t):
    lo, hi = t * L.P, (t + 1) * L.P
    X = torch.cat(L.Xtr[lo:hi]); Y = torch.arange(lo, hi).repeat_interleave(NTR)
    return X, Y

def test_upto(L, t):
    hi = (t + 1) * L.P
    X = torch.cat(L.Xte[:hi]); Y = torch.arange(hi).repeat_interleave(NTE)
    return X, Y

def baselines(kind, k=20):
    """Per-lesson numbers already measured by long_run.py (plain, plain_replay, saved_only, ours_notmine, big...)."""
    p = os.path.join(POC, "results", f"long_run_{kind}_k{k}_seed0.json")
    return {s["task"]: s for s in json.load(open(p))["steps"]}

CHECK = (1, 5, 10, 20, 30, 40, 50, 60)
