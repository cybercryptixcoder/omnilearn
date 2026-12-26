"""Writes eval/CHARTS.json for the app: per base, per method, per grouping, mean accuracy and 95% interval over seeds
at the lessons omnibench scores (1, 10, 30, 60), test rows, plus numbers held at lesson 60 and seeds used."""
import json, glob, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import omnibench as ob
R = os.path.join(ob.EVAL, "results")
SETS = {"base_v1": "base_v1", "v1_mlp_2m": "v1_mlp_2m", "res_mlp": "res_mlp", "res_mlp_3m": "res_mlp_3m", "res_big_3m": "res_big_3m", "v1_mlp_2m+copies": "aug_v1_mlp_2m", "res_mlp+copies": "aug_res_mlp"}
METHODS = [("Gaussians + experts", "statfuse", 0), ("Gaussians + experts + copies", "statfuse_aug", 0),
           ("Statistics head D=2048", "analytic_rf", 0), ("Retrain on everything (ceiling)", "baselines/big", 0),
           ("Retrain on everything with copies (ceiling)", "big_aug", 0),
           ("Network on 44 saved/cat (same memory)", "baselines/saved_only", 44), ("Network on 29 saved/cat with copies (same memory)", "saved_aug", 29),
           ("Network on 20 saved/cat", "baselines/saved_only", 20), ("Experts + router on 20 saved/cat (Dec 26 PoC)", "baselines/ref_experts", 20),
           ("Plain network", "baselines/plain", 0)]
out = {"note": "test rows; accuracy over all categories taught so far; mean and 95% interval over seeds; numbers = all numbers held at lesson 60",
       "lessons": [1, 10, 30, 60], "bases": {}}
for bname, ft in SETS.items():
    B = {}
    for label, d, k in METHODS:
        runs = []
        for f in glob.glob(os.path.join(R, d, f"*_k{k}_s*_T60_test_{ft}.json")):
            try: runs.append(json.load(open(f)))
            except Exception: pass
        if not runs: continue
        M = {"numbers_at_60": int(np.mean([r["rows"][-1]["stored_floats"] + r["rows"][-1]["param_floats"] for r in runs]))}
        for kind in ("lookalike", "random"):
            rr = [r for r in runs if r["cfg"]["kind"] == kind]
            if not rr: continue
            pts = []
            for les in out["lessons"]:
                v = [x["acc"] for r in rr for x in r["rows"] if x["lesson"] == les]
                m, h = ob.ci(v); pts.append({"lesson": les, "mean": round(100 * m, 2), "ci95": None if h != h else round(100 * h, 2), "seeds": len(v)})
            M[kind] = pts
        B[label] = M
    out["bases"][bname] = B
json.dump(out, open(os.path.join(ob.EVAL, "CHARTS.json"), "w"), indent=1); print("wrote", sum(len(b) for b in out["bases"].values()), "series")
