"""The one consistent table: every verified head and baseline, test rows, lessons 30 and 60, both groupings,
mean over seeds (95% interval), and memory held at lesson 60 as raw-drawing equivalents per category
(numbers held x 4 bytes / 784 bytes per 28x28 drawing / 300 categories). Usage: python3 consistent_table.py"""
import json, glob, os, numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import omnibench as ob
R = os.path.join(ob.EVAL, "results")
ROWS = [  # label, results dir, feats tag, k
    ("Big network retrained on everything (ceiling, breaks the rules)", "baselines/big", "base_v1", 0),
    ("Network trained on 20 saved drawings/cat", "baselines/saved_only", "base_v1", 20),
    ("Experts + router on 20 saved drawings/cat (Dec 26 PoC)", "baselines/ref_experts", "base_v1", 20),
    ("Network trained on 44 saved drawings/cat (= memory of Gaussians + experts)", "baselines/saved_only", "base_v1", 44),
    ("Experts + router on 44 saved drawings/cat (= memory of Gaussians + experts)", "baselines/ref_experts", "base_v1", 44),
    ("Network trained on 148 saved drawings/cat (= memory of statistics head)", "baselines/saved_only", "base_v1", 148),
    ("Shared-covariance LDA (no drawings)", "baselines/slda", "base_v1", 0),
    ("Statistics head, D=2048 (integrator)", "analytic_rf", "base_v1", 0),
    ("Ridge router, D=6144 (router stream)", "stats_router", "base_v1", 0),
    ("Gaussians + experts (mechanisms stream)", "statfuse", "base_v1", 0),
    ("-- richer read-out of the same base (640 numbers) --", None, None, None),
    ("Big network retrained on everything (ceiling)", "baselines/big", "feats_multi", 0),
    ("Network trained on 236 saved drawings/cat (= memory of ridge router)", "baselines/saved_only", "feats_multi", 236),
    ("Ridge router, D=6144 (router stream)", "stats_router", "feats_multi", 0),
    ("-- newest base v1_mlp_2m (same size and cost as v1) --", None, None, None),
    ("Big network retrained on everything (ceiling)", "baselines/big", "v1_mlp_2m", 0),
    ("Statistics head, D=2048", "analytic_rf", "v1_mlp_2m", 0),
    ("Network trained on 44 saved drawings/cat (= memory of Gaussians + experts)", "baselines/saved_only", "v1_mlp_2m", 44),
    ("Experts + router on 44 saved drawings/cat", "baselines/ref_experts", "v1_mlp_2m", 44),
    ("Gaussians + experts", "statfuse", "v1_mlp_2m", 0),
    ("-- residual base res_mlp (776k weights, about 3x v1's browser cost) --", None, None, None),
    ("Big network retrained on everything (ceiling)", "baselines/big", "res_mlp", 0),
    ("Statistics head, D=2048", "analytic_rf", "res_mlp", 0),
    ("Network trained on 44 saved drawings/cat (= memory of Gaussians + experts)", "baselines/saved_only", "res_mlp", 44),
    ("Gaussians + experts", "statfuse", "res_mlp", 0),
    ("-- res_mlp_3m (same network as res_mlp, trained twice as long; same browser cost) --", None, None, None),
    ("Big network retrained on everything (ceiling)", "baselines/big", "res_mlp_3m", 0),
    ("Network trained on 44 saved drawings/cat (= memory of Gaussians + experts)", "baselines/saved_only", "res_mlp_3m", 44),
    ("Gaussians + experts", "statfuse", "res_mlp_3m", 0),
    ("-- res_big_3m (1.2M weights, 160 numbers, ~1.4x the browser cost) --", None, None, None),
    ("Big network retrained on everything (ceiling)", "baselines/big", "res_big_3m", 0),
    ("Network trained on 44 saved feature rows/cat (= memory of Gaussians + experts)", "baselines/saved_only", "res_big_3m", 44),
    ("Gaussians + experts", "statfuse", "res_big_3m", 0),
    ("-- newest base with 4 varied copies per drawing (learning and answering) --", None, None, None),
    ("Big network retrained on everything, same copies (ceiling)", "big_aug", "aug_v1_mlp_2m", 0),
    ("Network on 29 saved drawings/cat, same copies (= same memory)", "saved_aug", "aug_v1_mlp_2m", 29),
    ("Gaussians + experts + copies + lesson term (mechanisms)", "statfuse_aug", "aug_v1_mlp_2m", 0),
    ("-- residual base with 4 varied copies per drawing --", None, None, None),
    ("Big network retrained on everything, same copies (ceiling)", "big_aug", "aug_res_mlp", 0),
    ("Network on 29 saved drawings/cat, same copies (= same memory)", "saved_aug", "aug_res_mlp", 29),
    ("Gaussians + experts + copies + lesson term (mechanisms)", "statfuse_aug", "aug_res_mlp", 0),
]
def cell(v):
    if not v: return "–"
    m, h = ob.ci(v); return f"{100*m:.1f}" + (f" ± {100*h:.1f}" if len(v) > 1 and h == h else "")
out = ["| Method | look-alike @30 | look-alike @60 | random @30 | random @60 | runs | memory, drawings/cat | flags |", "|---|---|---|---|---|---|---|---|"]
for label, d, ft, k in ROWS:
    if d is None: out.append(f"| **{label}** | | | | | | | |"); continue
    runs = []
    for f in glob.glob(os.path.join(R, d, f"*_k{k}_s*_T60_test_{ft}.json")):
        try: runs.append(json.load(open(f)))
        except Exception: pass
    c = []
    for kind in ("lookalike", "random"):
        for les in (30, 60):
            c.append(cell([x["acc"] for r in runs if r["cfg"]["kind"] == kind for x in r["rows"] if x["lesson"] == les]))
    mem = [r["rows"][-1]["stored_floats"] + r["rows"][-1]["param_floats"] for r in runs]
    memtxt = f"{np.mean(mem) * 4 / 784 / 300:.0f}" if mem else "–"
    if d == "saved_aug" and mem: memtxt = f"29 as raw drawings ({memtxt} as the 5 stored views)"
    flags = sorted({fl for r in runs for fl in r["flags"]}); 
    out.append(f"| {label} | " + " | ".join(c) + f" | {len(runs)} | {memtxt} | {', '.join(flags) if flags else 'none'} |")
txt = "\n".join(out); print(txt); open(os.path.join(ob.EVAL, "CONSISTENT_TABLE.md"), "w").write(
    "# One consistent table (test rows, lesson 60 = all 300 categories)\n\nMean over runs (seeds x groupings run), 95% interval over seeds. "
    "Memory = every number the learner holds at lesson 60 (summaries, saved features, weights) x 4 bytes, divided by 784 bytes "
    "(one raw 28x28 drawing) and by 300 categories.\n\n" + txt + "\n")
