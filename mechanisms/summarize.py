import json, glob, statistics as st
M = ["ridge", "gauss", "gauss16", "gauss16+experts", "fused", "big", "saved_only"]
for kind in ("lookalike", "random"):
    runs = [json.load(open(f))["steps"] for f in sorted(glob.glob(f"results/curves_{kind}_s*.json"))]
    print(f"\n{kind}: {len(runs)} seeds")
    print("| lesson | " + " | ".join(M) + " | gap gauss16+experts - ridge |")
    print("|" + "---|" * (len(M) + 2))
    for i, rec in enumerate(runs[0]):
        vals = {m: [r[i][m] for r in runs] for m in M}
        f = lambda v: f"{st.mean(v):.1f}" + (f" ±{st.stdev(v):.1f}" if len(v) > 1 else "")
        gap = [a - b for a, b in zip(vals["gauss16+experts"], vals["ridge"])]
        print(f"| {rec['lesson']} | " + " | ".join(f(vals[m]) for m in M) + f" | {st.mean(gap):+.1f} |")
