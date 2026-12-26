"""Collects the run results into demo/results.json for the demo page and prints a summary."""
import glob, json, os
from common import ROOT, RESULTS
R = lambda f: json.load(open(f)) if os.path.exists(f) else None
pct = lambda v: None if v is None else round(100 * v, 1)
NAMES = [("plain", "Plain network"), ("plain_replay", "Plain + practise on saved drawings"),
         ("saved_only", "Network trained on saved drawings only"), ("ours", "Experts + router"),
         ("ours_notmine", "Experts + router, with not one of mine"), ("ours_oracle", "Experts told the right lesson"),
         ("big", "One big model on all data (keeps everything)")]
out = {"long": {}, "skills": {}}
for g in ("lookalike", "random"):
    for f in sorted(glob.glob(os.path.join(RESULTS, f"long_run_{g}_k*_seed0.json"))):
        d = R(f); key = f"{g}-{d['k']}"
        out["long"][key] = {"k": d["k"], "groups_kind": g, "tasks": d["tasks"], "per_task": d["per_task"],
            "examples": d["groups"][:6],
            "curve": [{k: (pct(v) if isinstance(v, float) and not k.startswith("time") else v) for k, v in s.items() if not k.endswith("_task1")} for s in d["steps"]],
            "task1": [pct(s["ours_notmine_task1"]) for s in d["steps"]], "task1_plain": [pct(s["plain_task1"]) for s in d["steps"]],
            "task1_replay": [pct(s["plain_replay_task1"]) for s in d["steps"]],
            "params": d["params"]}
for f in sorted(glob.glob(os.path.join(RESULTS, "skills_k*_seed0.json"))):
    d = R(f); last = d["steps"][-1]
    out["skills"][str(d["k"])] = {"skills": d["skills"], "router_acc": pct(last["router_acc"]),
        "balanced": {m: pct(sum(last[m + "_per_skill"]) / 4) for m, _ in NAMES if m + "_per_skill" in last},
        "per_skill": {m: [pct(v) for v in last[m + "_per_skill"]] for m, _ in NAMES if m + "_per_skill" in last},
        "big": pct(last["big"]), "steps": [{m: pct(s[m]) for m, _ in NAMES} for s in d["steps"]]}
out["names"] = dict(NAMES)
json.dump(out, open(os.path.join(ROOT, "demo", "results.json"), "w"))
for key, v in out["long"].items():
    s = v["curve"][-1]; print(key, "lesson", s["task"], {m: s.get(m) for m, _ in NAMES}, "router", s["router_acc"])
for k, v in out["skills"].items(): print("skills k", k, v["balanced"], "router", v["router_acc"])
