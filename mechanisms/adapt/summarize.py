import json, glob, os
HERE = os.path.dirname(os.path.abspath(__file__)); out = {}
for f in sorted(glob.glob(os.path.join(HERE, "results_*.json"))):
    if "summary" in f: continue
    d = json.load(open(f)); name = os.path.basename(f)[8:-5]
    if "steps" in d:
        rows = {s["task"]: {k: (round(v * 100, 2) if isinstance(v, float) and k in ("softmax", "frozen", "transport", "oracle", "acc", "acc_tta") else v)
                            for k, v in s.items() if k in ("softmax", "frozen", "transport", "oracle", "acc", "acc_tta", "lesson_s")}
                for s in d["steps"] if any(k in s for k in ("softmax", "acc"))}
        out[name] = {"args": d.get("args"), "by_lesson": rows}
    else: out[name] = d
    print(name); [print("  ", t, r) for t, r in out[name].get("by_lesson", {}).items()] if "by_lesson" in out[name] else print("  ", d.get("final_acc"))
json.dump(out, open(os.path.join(HERE, "results_summary.json"), "w"), indent=1)
