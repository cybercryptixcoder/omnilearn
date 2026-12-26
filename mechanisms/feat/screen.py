import sys, json, time; sys.path.insert(0, "/mnt/project-files/omnilearn-night/mechanisms/feat")
from core import *
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--groups", default="lookalike"); ap.add_argument("--D", type=int, default=2048)
ap.add_argument("--kind", default="relu"); ap.add_argument("--scale", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--bias", type=float, default=0.5); ap.add_argument("--checks", default="10,30,60")
a = ap.parse_args()
L = lessons(a.groups); phi = FeatMap(a.D, a.kind, a.scale, a.seed, bias=a.bias)
tag = f"{a.groups}_{a.kind}_s{a.scale:g}_b{a.bias:g}_D{a.D}_seed{a.seed}"
t0 = time.time(); r = run(L, phi, a.D, checks=tuple(int(x) for x in a.checks.split(",")), tag=tag); r["total_s"] = time.time() - t0; r["args"] = vars(a)
os.makedirs(os.path.join(OUT, "results"), exist_ok=True)
json.dump(r, open(os.path.join(OUT, "results", f"screen_{tag}.json"), "w"), indent=1)
print("total", round(time.time() - t0, 1))
