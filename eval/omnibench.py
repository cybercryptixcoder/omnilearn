"""omnibench: the shared, audited scoring setup for the omnilearn night streams.

One command scores any learner on fixed lessons, seeds and saved-drawing budgets, compares it with every baseline
on the SAME seeds (paired), and audits it for leaks. Compatible with shared/bench.py learners.

LEARNER INTERFACE (a .py file with make(n_classes_total, dim, **kw) -> object)
    make(n, dim, k=..., seed=...)      k and seed are passed only if make() accepts them
    learn(X, Y, lesson[, saved])       X (n,dim) float32, Y (n,) global class ids, lesson 0-based.
                                       saved (optional 4th arg): LongTensor of row positions in X that the learner MAY keep
                                       (k per class, fixed by the harness, identical for every method). Everything else
                                       in X must be gone after learn() returns, apart from fixed-size summaries.
    predict(X) -> (n,) class ids or (n, n_seen) scores, over classes taught so far. Called on a deep COPY of the
                                       learner, so nothing learned at test time survives.
    route(X) -> (n,) lesson ids        optional, reported as router accuracy
    memory_report() -> dict            optional, self-report; the harness also measures memory itself

PROTOCOL
    Data: 300 Quick, Draw! lesson categories (never among the base's 45), 1500 drawings each, frozen base v1 features
          (or --feats file.pt: {category: (1500,dim) tensor}, already normalised, from a base trained ONLY on base cats;
          or raw 28x28 drawings as uint8 rows of 784 if the learner module sets RAW = True).
    Rows per category: 0-1099 train, 1100-1199 validation, 1200-1499 test.
          --split val  : learn on rows 0-1099, score on 1100-1199  (use this for ALL tuning)
          --split test : learn on rows 0-1199, score on 1200-1499  (final claims only; never tune on it)
    Lessons: 60 lessons x 5 categories, grouping 'lookalike' or 'random', order fixed per seed (splits/lessons.json;
          seed 0 = the repo's long_run.py and shared/bench.py lessons).
    Saved drawings: k per category in {0,5,20,100}, nested (the 5 are inside the 20 are inside the 100), fixed per
          (seed, category) in splits, identical for every method.
    Score: accuracy on held-out rows of every category taught so far, at lessons 1, 10, 30, 60.

AUDIT (every run, measured by the harness, not self-reported)
    stored_floats    all non-parameter numbers held in the learner's state after each lesson
    param_floats     all parameters (weights) held
    copied_rows      rows of state tensors that exactly equal a training row; flagged if > k x classes so far
    batch_agree      final predictions on the whole eval set vs on 8 shuffled chunks (1.0 = no test-time pooling)
    cost growth      seconds per lesson, first 5 vs last 5 lessons

USAGE
    python3 omnibench.py my_learner.py --quick           k=20, both groupings, seeds 0-2, 30 lessons (~minutes)
    python3 omnibench.py my_learner.py --full            k 0/5/20/100, both groupings, seeds 0-4, 60 lessons
    python3 omnibench.py my_learner.py --k 5 20 --groups lookalike --seeds 0 1 2 --lessons 60 --split val
    python3 omnibench.py --table my_learner.py           re-print the table from saved runs
Runs are cached in eval/results/<learner>/ ; baselines live in eval/results/baselines_* (run with --baselines).
"""
import argparse, copy, hashlib, importlib.util, inspect, json, math, os, sys, time
import numpy as np, torch

D = "/mnt/project-files/cl-poc"
EVAL = os.path.dirname(os.path.abspath(__file__))
P, T_MAX = 5, 60
SEEDS_ALL, KS_ALL, KINDS = [0, 1, 2, 3, 4], [0, 5, 20, 100], ["lookalike", "random"]
BASELINES = ["plain", "ncm", "slda", "plain_saved", "saved_only", "ref_experts", "big"]
SHOTS = 0     # set by main for the few-shot track; table() reads it
TCRIT = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}

# ---------------- data ----------------
SPLIT = json.load(open(f"{D}/data/split.json")); ALLC = SPLIT["tasks"]
_F = {}
def feats(spec):
    if spec not in _F:
        if spec == "raw":      # 28x28 drawings as uint8 rows of 784, for learners that set RAW = True
            _F[spec] = {c: torch.from_numpy(np.load(f"{D}/data/quickdraw/{c.replace(' ', '_')}.npy")[:1500].copy()) for c in ALLC}
        elif spec == "base_v1":
            C = torch.load(f"{D}/data/task_feats.pt"); n = torch.load(f"{D}/weights/feat_norm.pt")
            _F[spec] = {c: ((C[c] - n["mean"]) / n["std"]).float().contiguous() for c in ALLC}
        else:
            C = torch.load(spec); _F[spec] = {c: C[c].float().contiguous() for c in ALLC}
            for c in ALLC: assert C[c].shape[0] >= 1500, f"{c}: need 1500 rows"
    return _F[spec]

def build_lessons():
    """Fixed lesson orders for every (grouping, seed). Look-alike grouping always uses base v1 TRAIN rows only."""
    path = os.path.join(EVAL, "splits", "lessons.json")
    if os.path.exists(path): return json.load(open(path))
    F = feats("base_v1"); out = {k: {} for k in KINDS}
    for s in SEEDS_ALL:
        rng = np.random.RandomState(s); pool = [ALLC[i] for i in rng.permutation(len(ALLC))][: T_MAX * P]
        out["random"][str(s)] = [pool[i * P:(i + 1) * P] for i in range(T_MAX)]
        rng = np.random.RandomState(s); pool = [ALLC[i] for i in rng.permutation(len(ALLC))][: T_MAX * P]
        M = torch.stack([F[c][:1200].mean(0) for c in pool]); M = M / M.norm(dim=1, keepdim=True)
        left, groups = list(range(len(pool))), []
        while left:
            x = left[0]; rest = sorted(left[1:], key=lambda j: -(M[x] @ M[j]).item())[: P - 1]
            g = [x] + rest; groups.append([pool[j] for j in g]); left = [j for j in left if j not in g]
        out["lookalike"][str(s)] = [groups[i] for i in rng.permutation(len(groups))]
    json.dump(out, open(path, "w"), indent=0); return out

def saved_perm(seed, cat, ntr):
    """Fixed order of train rows for saving; the first k are the k saved drawings (nested across k)."""
    h = int(hashlib.md5(f"{seed}:{cat}".encode()).hexdigest()[:8], 16)
    return torch.tensor(np.random.RandomState(h).permutation(ntr)[:300])

# ---------------- audit ----------------
def scan(obj, seen=None, acc=None):
    """Sum numbers held anywhere in obj: parameters vs everything else. Returns (param_floats, data_floats, data_tensors)."""
    if seen is None: seen, acc = set(), {"param": 0, "data": 0, "tensors": []}
    if id(obj) in seen: return acc
    seen.add(id(obj))
    if isinstance(obj, torch.nn.Parameter): acc["param"] += obj.numel()
    elif isinstance(obj, torch.Tensor):
        acc["data"] += obj.numel(); acc["tensors"].append(obj)
    elif isinstance(obj, np.ndarray):
        if obj.dtype != object: acc["data"] += obj.size; acc["tensors"].append(torch.from_numpy(np.ascontiguousarray(obj)))
        else:
            for v in obj.flat: scan(v, seen, acc)
    elif isinstance(obj, torch.optim.Optimizer):
        for st in obj.state.values(): scan(st, seen, acc)
    elif isinstance(obj, torch.nn.Module):
        for p in obj.parameters(recurse=False): scan(p, seen, acc)
        for b in obj.buffers(recurse=False): scan(b, seen, acc)
        for m in obj.children(): scan(m, seen, acc)
        for k, v in vars(obj).items():
            if k not in ("_parameters", "_buffers", "_modules"): scan(v, seen, acc)
    elif isinstance(obj, dict):
        for v in obj.values(): scan(v, seen, acc)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for v in obj: scan(v, seen, acc)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type) and not inspect.ismodule(obj) \
            and not inspect.isfunction(obj) and not inspect.ismethod(obj):
        scan(vars(obj), seen, acc)
    return acc

def row_keys(X, proj):
    """Two independent random projections per row, rounded: an exact copy matches both, an unrelated row almost never."""
    return set(map(tuple, np.round((X.double() @ proj).numpy(), 6).tolist()))

def copied_rows(tensors, dim, keyset, proj):
    n = 0
    for t in tensors:
        if t.dim() >= 2 and t.shape[-1] == dim and t.dtype in (torch.float32, torch.float64, torch.uint8, torch.float16):
            R = t.reshape(-1, dim).float().double()
            ks = np.round((R @ proj).numpy(), 6)
            n += sum(1 for v in map(tuple, ks.tolist()) if v in keyset)
    return n

# ---------------- one run ----------------
def load_learner(path):
    spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
    mod = importlib.util.module_from_spec(spec); sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(mod); return mod

_KIND = {}
def k_independent(path):
    """True if the learner never receives the saved-drawing positions (so k does not change it)."""
    if path not in _KIND:
        mod = load_learner(path); L = mod.make(10, 128)
        _KIND[path] = len(inspect.signature(L.learn).parameters) < 4
    return _KIND[path]

def to_labels(p):
    p = torch.as_tensor(p)
    return p.argmax(1) if p.dim() == 2 else p.long()

def run_one(cfg):
    path, kind, k, seed, T, split, fspec = cfg["learner"], cfg["kind"], cfg["k"], cfg["seed"], cfg["T"], cfg["split"], cfg["feats"]
    torch.set_num_threads(cfg.get("threads", 1)); torch.manual_seed(seed); np.random.seed(seed)
    F = feats(fspec); groups = build_lessons()[kind][str(seed)][:T]; cats = [c for g in groups for c in g]
    ntr = 1100 if split == "val" else 1200
    ev = slice(1100, 1200) if split == "val" else slice(1200, 1500); nev = ev.stop - ev.start
    Xtr = [F[c][:ntr] for c in cats]; Xev = [F[c][ev] for c in cats]; dim = Xtr[0].shape[1]
    perms = [saved_perm(seed, c, ntr) for c in cats]
    shots = cfg.get("shots") or 0
    if shots:   # few-shot track: each lesson brings only `shots` drawings per category (the saved ones come first)
        assert shots <= 300 and k <= shots
        Xtr = [x[pm[:shots]] for x, pm in zip(Xtr, perms)]; perms = [torch.arange(shots) for _ in perms]; ntr = shots
    mod = load_learner(path); sig = inspect.signature(mod.make).parameters
    if getattr(mod, "RAW", False) and fspec != "raw":
        fspec = cfg["feats"] = "raw"; F = feats("raw"); Xtr = [F[c][:ntr] for c in cats]; Xev = [F[c][ev] for c in cats]; dim = 784
    kw = {n: v for n, v in (("k", k), ("seed", seed)) if n in sig or any(p.kind == p.VAR_KEYWORD for p in sig.values())}
    L = mod.make(len(cats), dim, **kw)
    takes_saved = len(inspect.signature(L.learn).parameters) >= 4
    checks = sorted({c for c in (1, 10, 30, 60) if c <= T} | {T})
    proj = torch.randn(dim, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(123)); keys = set()
    rows, times, first_acc = [], [], None
    for t in range(T):
        lo, hi = t * P, (t + 1) * P
        X = torch.cat(Xtr[lo:hi]); Y = torch.arange(lo, hi).repeat_interleave(ntr)
        saved = torch.cat([j * ntr + perms[c][:k] for j, c in enumerate(range(lo, hi))]) if k else torch.zeros(0, dtype=torch.long)
        keys |= row_keys(X, proj)
        t0 = time.time()
        if takes_saved: L.learn(X.clone(), Y.clone(), t, saved.clone())
        else: L.learn(X.clone(), Y.clone(), t)
        times.append(time.time() - t0); del X
        if t + 1 in checks:
            prep = 0.0
            if hasattr(L, "prepare"):        # optional hook: finish training from what the learner holds (e.g. big)
                t0 = time.time(); L.prepare(); prep = time.time() - t0
            st = scan(L); cr = copied_rows(st["tensors"], dim, keys, proj)
            Xe = torch.cat(Xev[:hi]); Ye = torch.arange(hi).repeat_interleave(nev)
            Lc = copy.deepcopy(L)
            with torch.no_grad(): p = to_labels(Lc.predict(Xe))
            ok = (p == Ye).float()
            r = {"lesson": t + 1, "acc": ok.mean().item(), "acc_lesson1": ok[:P * nev].mean().item(),
                 "acc_newest": ok[lo * nev:].mean().item(), "learn_s": times[-1], "prepare_s": prep,
                 "stored_floats": st["data"], "param_floats": st["param"], "copied_rows": cr,
                 "allowed_rows": k * hi, "replay_floats_budget": k * hi * dim}
            if t == 0: first_acc = r["acc_lesson1"]
            r["forgetting_lesson1"] = first_acc - r["acc_lesson1"]
            if hasattr(Lc, "route"):
                with torch.no_grad(): r["router_acc"] = (torch.as_tensor(Lc.route(Xe)).long() == Ye // P).float().mean().item()
            if t + 1 == T:   # test-time pooling check
                perm = torch.randperm(len(Xe), generator=torch.Generator().manual_seed(7)); q = torch.empty_like(p)
                for ch in perm.chunk(8):
                    Lc2 = copy.deepcopy(L)
                    with torch.no_grad(): q[ch] = to_labels(Lc2.predict(Xe[ch]))
                r["batch_agree"] = (q == p).float().mean().item()
            if hasattr(L, "memory_report"):
                try: r["self_report"] = L.memory_report()
                except Exception as e: r["self_report"] = str(e)
            rows.append(r)
    flags = []
    if any(r["copied_rows"] > r["allowed_rows"] for r in rows): flags.append("keeps more training rows than allowed")
    if rows[-1].get("batch_agree", 1) < 0.995: flags.append("predictions depend on the test batch")
    if T >= 20 and np.mean(times[-5:]) > 3 * np.mean(times[1:6]) + 0.5: flags.append("cost per lesson grows")
    return {"cfg": cfg, "rows": rows, "time_first5": float(np.mean(times[:5])), "time_last5": float(np.mean(times[-5:])),
            "flags": flags, "lessons": groups}

# ---------------- driver ----------------
def key(c): return (f"{c['kind']}_k{c['k']}_s{c['seed']}_T{c['T']}_{c['split']}_{os.path.basename(c['feats']).replace('.pt','')}"
                    + (f"_shots{c['shots']}" if c.get("shots") else ""))

def out_dir(learner, fspec):
    name = os.path.splitext(os.path.basename(learner))[0]
    if os.path.dirname(os.path.abspath(learner)) == os.path.join(EVAL, "baselines"): name = "baselines/" + name
    return os.path.join(EVAL, "results", name)

def _work(cfg):
    p = os.path.join(out_dir(cfg["learner"], cfg["feats"]), key(cfg) + ".json")
    if os.path.exists(p) and not cfg.get("force"): return p
    try: res = run_one(cfg)
    except Exception as e:
        import traceback; res = {"cfg": cfg, "error": traceback.format_exc()}
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".part"; json.dump(res, open(tmp, "w")); os.replace(tmp, p)
    print("done", key(cfg), os.path.basename(cfg["learner"]), ("ERROR" if "error" in res else
          f"acc@{res['rows'][-1]['lesson']}={res['rows'][-1]['acc']:.3f}"), flush=True)
    return p

def ci(v):
    v = np.array(v, float); n = len(v)
    if n < 2: return float(v.mean()), float("nan")
    return float(v.mean()), float(TCRIT.get(n - 1, 1.96) * v.std(ddof=1) / math.sqrt(n))

def load_runs(learner, fspec, split):
    d = out_dir(learner, fspec); res = {}
    if not os.path.isdir(d): return res
    for f in os.listdir(d):
        if not f.endswith(".json") or f.startswith("TABLE"): continue
        r = None
        for _ in range(15):          # the shared folder can show a new file before its contents arrive
            try: r = json.load(open(os.path.join(d, f))); break
            except (json.JSONDecodeError, OSError): time.sleep(2)
        if r is None: print("could not read", f); continue
        if "error" in r or r["cfg"]["split"] != split or r["cfg"]["feats"] != fspec or (r["cfg"].get("shots") or 0) != SHOTS: continue
        c = r["cfg"]; res[(c["kind"], c["k"], c["seed"], c["T"])] = r
    return res

def table(learner, fspec="base_v1", split="test", out=None):
    mine = load_runs(learner, fspec, split); indep = k_independent(learner)
    bases = {b: load_runs(os.path.join(EVAL, "baselines", b + ".py"), fspec, split) for b in BASELINES}
    lines = [f"# omnibench: {os.path.basename(learner)}  (split={split}, feats={os.path.basename(fspec)})", "",
             "Mean accuracy over seeds with 95% interval. Delta = paired difference vs that baseline on the same seeds.", "",
             ("This learner keeps no saved drawings; its one result is shown against every saved-drawing budget." if indep else ""), "",
             "| groups | saved/cat | lesson | seeds | this learner | plain | class means | shared-covariance LDA | plain+saved | saved only | experts+router (repo) | big (ceiling) | delta vs best rule-abiding baseline |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    flags = set(); grp = {}
    for (kind, k, s, T), r in mine.items():
        flags |= set(r["flags"])
        for kk in (KS_ALL if indep else [k]):
            for row in r["rows"]: grp.setdefault((kind, kk, row["lesson"]), {})[s] = (row, T)
    for (kind, k, les) in sorted(grp):
        d = grp[(kind, k, les)]; seeds = sorted(d)
        m, h = ci([d[s][0]["acc"] for s in seeds]); cells = []; best = None
        for b in BASELINES:
            vals = []
            for s in seeds:
                kb = 0 if k_independent(os.path.join(EVAL, "baselines", b + ".py")) else k
                bk = bases[b].get((kind, kb, s, 60)) or bases[b].get((kind, kb, s, d[s][1]))
                row = next((x for x in bk["rows"] if x["lesson"] == les), None) if bk else None
                if row: vals.append(row["acc"])
            if vals and len(vals) == len(seeds):
                bm, bh = ci(vals); cells.append(f"{100*bm:.1f}±{100*bh:.1f}")
                if b != "big" and (best is None or bm > best[0]): best = (bm, vals, b)
            else: cells.append("–")
        if best:
            dm, dh = ci([d[s][0]["acc"] - best[1][i] for i, s in enumerate(seeds)])
            delta = f"{100*dm:+.1f}±{100*dh:.1f} vs {best[2]}"
        else: delta = "–"
        lines.append(f"| {kind} | {k} | {les} | {len(seeds)} | **{100*m:.1f}±{100*h:.1f}** | " + " | ".join(cells) + f" | {delta} |")
    last = [r["rows"][-1] for r in mine.values()]
    if last:
        lines += ["", "## Audit (measured by the harness)", "",
                  f"- stored numbers at the end (not weights): {min(x['stored_floats'] for x in last):,} to {max(x['stored_floats'] for x in last):,}",
                  f"- weights at the end: {min(x['param_floats'] for x in last):,} to {max(x['param_floats'] for x in last):,}",
                  f"- training rows kept as exact copies (max): {max(x['copied_rows'] for x in last):,}; allowed k x classes",
                  f"- replay budget it is compared at (k x classes x dim floats): {sorted({x['replay_floats_budget'] for x in last})}",
                  f"- test-batch agreement (min): {min(x.get('batch_agree', 1) for x in last):.4f}",
                  f"- seconds per lesson, first 5 vs last 5 (mean): {np.mean([r['time_first5'] for r in mine.values()]):.2f} vs {np.mean([r['time_last5'] for r in mine.values()]):.2f}",
                  f"- FLAGS: {sorted(flags) if flags else 'none'}"]
        ra = [x["router_acc"] for x in last if "router_acc" in x]
        if ra: lines.append(f"- router picks the right lesson at the end (mean): {100*np.mean(ra):.1f}%")
    txt = "\n".join(lines); print(txt)
    if out: open(out, "w").write(txt + "\n")
    return txt

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("learner", nargs="?"); ap.add_argument("--quick", action="store_true"); ap.add_argument("--full", action="store_true")
    ap.add_argument("--k", type=int, nargs="+"); ap.add_argument("--groups", nargs="+", choices=KINDS); ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--lessons", type=int); ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--feats", default="base_v1", help="base_v1, raw (or set RAW = True in the learner), or a .pt file"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--baselines", action="store_true", help="run all baselines for the chosen grid")
    ap.add_argument("--shots", type=int, default=0, help="few-shot track: drawings per category in each lesson (<=100)")
    ap.add_argument("--skip", nargs="*", default=[], help="baselines to leave out with --baselines")
    ap.add_argument("--table", action="store_true"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args(); global SHOTS; SHOTS = a.shots
    if a.full: ks, kinds, seeds, T = KS_ALL, KINDS, SEEDS_ALL, 60
    else: ks, kinds, seeds, T = [20], KINDS, [0, 1, 2], 30
    ks, kinds, seeds, T = a.k or ks, a.groups or kinds, a.seeds if a.seeds is not None else seeds, a.lessons or T
    build_lessons()
    if a.learner and getattr(load_learner(os.path.abspath(a.learner)), "RAW", False): a.feats = "raw"
    feats(a.feats)                       # load once before forking
    learners = [os.path.join(EVAL, "baselines", b + ".py") for b in BASELINES if b not in a.skip] if a.baselines else [os.path.abspath(a.learner)]
    if a.table:
        for l in learners: table(l, a.feats, a.split, os.path.join(out_dir(l, a.feats), f"TABLE_{a.split}.md"))
        return
    cfgs = []
    for l in learners:
        indep = k_independent(l)       # never receives saved drawings: one run (k=0), compared with every budget
        for kd in kinds:
            for k in ([0] if indep else [k for k in ks if k > 0]):
                for sd in seeds:
                    cfgs.append(dict(learner=l, kind=kd, k=min(k, a.shots) if a.shots else k, seed=sd, T=T, split=a.split,
                                     feats=a.feats, force=a.force, shots=a.shots))
    # longest jobs first
    cfgs.sort(key=lambda c: ({0: 0, 20: 0, 5: 1, 100: 2}.get(c["k"], 3), c["seed"]))   # default budget first
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool: list(pool.imap_unordered(_work, cfgs))
    for l in learners:
        table(l, a.feats, a.split, os.path.join(out_dir(l, a.feats), f"TABLE_{a.split}.md"))

if __name__ == "__main__": main()
