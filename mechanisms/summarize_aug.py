import json, glob, sys, statistics as st
TAG = sys.argv[1] if len(sys.argv) > 1 else "mlp2m_s1"
M = ["ridge", "gauss16+experts", "copies_gauss16", "copies_gauss16+experts"]
for kind in ("lookalike", "random"):
    runs = [json.load(open(f))["steps"] for f in sorted(glob.glob(f"results/curvesaug_{TAG}_{kind}_s*.json"))]
    if not runs: continue
    print(f"\n{kind}: {len(runs)} seeds (base v1_mlp_2m, test rows)")
    print("| lesson | statistics head | Gaussians + experts | copies: Gaussians | **copies: Gaussians + experts** |")
    print("|---|---|---|---|---|")
    for i, rec in enumerate(runs[0]):
        f = lambda v: f"{st.mean(v):.1f}" + (f" ±{st.stdev(v):.1f}" if len(v) > 1 else "")
        print(f"| {rec['lesson']} | " + " | ".join(f([r[i][m] for r in runs]) for m in M) + " |")
