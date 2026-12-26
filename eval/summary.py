"""One compact table across learners: accuracy (mean of seeds, 95% interval) at lessons 30 and 60 for both groupings,
at one saved-drawing budget, plus what each learner holds at the end, as 'saved drawings per category' equivalents.
Usage: python3 summary.py --k 20 [--split test] learner.py ...   (baselines are always included)"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import omnibench as ob
ap = argparse.ArgumentParser(); ap.add_argument("learners", nargs="*"); ap.add_argument("--k", type=int, default=20)
ap.add_argument("--split", default="test"); ap.add_argument("--feats", default="base_v1"); ap.add_argument("--out")
a = ap.parse_args()
NAMES = {"plain": "Plain network (forgets)", "ncm": "Class means only", "slda": "Shared-covariance LDA",
         "plain_saved": "Plain network practising on saved drawings", "saved_only": "Network trained on saved drawings only",
         "ref_experts": "Experts + router (repo, Dec 26 PoC)", "big": "Big network retrained on everything (ceiling, breaks rules)"}
rows = [(NAMES[b], os.path.join(ob.EVAL, "baselines", b + ".py")) for b in ob.BASELINES]
rows += [(os.path.splitext(os.path.basename(l))[0], os.path.abspath(l)) for l in a.learners]
out = [f"Saved drawings per category: {a.k} (methods that keep none ignore this). Split: {a.split}. Mean of seeds, 95% interval.", "",
       "| Method | look-alike @30 | look-alike @60 | random @30 | random @60 | seeds | numbers held at the end (as saved drawings per category) |",
       "|---|---|---|---|---|---|---|"]
for name, path in rows:
    runs = ob.load_runs(path, a.feats, a.split); kk = 0 if ob.k_independent(path) else a.k
    cells, seeds, mem = [], set(), []
    for kind in ob.KINDS:
        for les in (30, 60):
            v = [next((r for r in run["rows"] if r["lesson"] == les), {}).get("acc") for (kd, k, s, T), run in runs.items() if kd == kind and k == kk]
            v = [x for x in v if x is not None]
            seeds |= {s for (kd, k, s, T) in runs if kd == kind and k == kk}
            if v: m, h = ob.ci(v); cells.append(f"{100*m:.1f} ± {100*(h if h == h else 0):.1f}")
            else: cells.append("–")
    for (kd, k, s, T), run in runs.items():
        if k == kk and run["rows"][-1]["lesson"] == 60: mem.append(run["rows"][-1]["stored_floats"] + run["rows"][-1]["param_floats"])
    memtxt = f"{np.mean(mem)/1e6:.2f}M (≈{np.mean(mem)/128/300:.0f})" if mem else "–"
    out.append(f"| {name} | " + " | ".join(cells) + f" | {len(seeds)} | {memtxt} |")
txt = "\n".join(out); print(txt)
if a.out: open(a.out, "w").write(txt + "\n")
