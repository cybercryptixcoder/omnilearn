"""Gather the headline numbers from results/*.json into results/summary.json."""
import json, glob, os
R = "/mnt/project-files/omnilearn-night/mechanisms/feat/results"; out = {}
def pct(x): return round(100 * x, 2)
for f in sorted(glob.glob(R + "/screen_*.json")):
    r = json.load(open(f)); k = os.path.basename(f)[7:-5]
    out[k] = {s["task"]: {"ridge": pct(s["ridge"]["acc"]), "lda": pct(s["lda"]["acc"]), "lda_lesson_right": pct(s["lda"]["lesson_right"]),
             "lda_within_lesson": pct(s["lda"]["within_lesson"]), "ridge_lesson_right": pct(s["ridge"]["lesson_right"]),
             "ridge_within_lesson": pct(s["ridge"]["within_lesson"]), "ridge_hp": s["ridge_hp"], "lda_hp": s["lda_hp"]} for s in r["steps"]}
    out[k]["numbers_kept"] = f"G {r['D']}x{r['D']} (symmetric: {r['D']*(r['D']+1)//2:,}) + {r['D']} per category"
for f in sorted(glob.glob(R + "/qda_*.json")):
    r = json.load(open(f)); k = os.path.basename(f)[:-5]
    out[k] = {s["task"]: {**{m: pct(v) for m, v in s["test"].items()}, "alpha": s["alpha"], "gamma": s["gamma"]} for s in r["steps"]}
    out[k]["numbers_kept"] = f"{r['numbers_kept_per_category']:,} per category (x300 = {300*r['numbers_kept_per_category']:,})"
for f in sorted(glob.glob(R + "/gen_*.json")):
    r = json.load(open(f)); k = os.path.basename(f)[:-5]; out[k] = {}
    for s in r["steps"]:
        d = {"qda_direct": pct(s["qda"]["acc"]), "lda_base_direct": pct(s["lda_base"]["acc"])}
        for v in ("shared", "full", "lowr16", "diag"):
            if "gen_" + v in s: d["sampled_" + v + "_lda"] = pct(s["gen_" + v]["lda"]["acc"]); d["sampled_" + v + "_ridge"] = pct(s["gen_" + v]["ridge"]["acc"])
        out[k][s["task"]] = d
for f in sorted(glob.glob(R + "/hybrid_*.json")):
    r = json.load(open(f)); k = os.path.basename(f)[:-5]; out[k] = {}
    for s in r["steps"]:
        d = {"head_alone": pct(s["head_alone"]["acc"]), "experts_within_lesson": pct(s["experts_within_lesson"]),
             "hybrid": pct(s["hybrid"]["acc"]), "hybrid_lesson_right": pct(s["hybrid"]["lesson_right"]), "hybrid_within_lesson": pct(s["hybrid"]["within_lesson"]),
             "hybrid_product": pct(s["hybrid_product"]["acc"]), "hard_route": pct(s["hard_route"]), "val_best": s["val_best"]}
        if "qda_alone" in s:
            d.update({"qda_alone": pct(s["qda_alone"]["acc"]), "hybrid_qda": pct(s["hybrid_qda"]["acc"]), "hybrid_qda_lesson_right": pct(s["hybrid_qda"]["lesson_right"]),
                      "hybrid_qda_within_lesson": pct(s["hybrid_qda"]["within_lesson"]), "qda_val_best": s["qda_val_best"],
                      "qda_plus_rf": pct(s["qda_plus_rf"]["acc"]), "qda_plus_rf_val": s["qda_plus_rf_val"]})
        out[k][s["task"]] = d
f = R + "/skills_cf_relu.json"
if os.path.exists(f): out["skills"] = json.load(open(f))["steps"]
json.dump(out, open(R + "/summary.json", "w"), indent=1)
print(json.dumps(out, indent=0)[:6000])
