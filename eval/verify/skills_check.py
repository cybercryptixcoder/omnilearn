"""Independent check of the four-skills claim (digits, clothing, doodles, spoken digits; one lesson of 10 categories
each, data/skills/skills.npz test flags). Base: res_mlp (base stream), learner: statfuse defaults, ceiling: 1024-wide
network on all training rows of all four skills (validation-picked size from BASELINE_TUNING.md, 15 passes)."""
import sys, types, json, os, numpy as np, torch
sys.path.insert(0, "/mnt/project-files/omnilearn-night/eval/baselines")
torch.set_num_threads(2); torch.manual_seed(0)
B = "/mnt/project-files/omnilearn-night/base"
os.environ["SF_NORM_PATH"] = f"{B}/weights/feat_norm_res_mlp.pt"
src = open("/tmp/basesrc/lib.py").read().replace('SPLIT = json.load(open(f"{W}/data/split.json"))', 'SPLIT = json.load(open("/mnt/project-files/cl-poc/data/split.json"))')
m = types.ModuleType("lib"); exec(compile(src, "lib.py", "exec"), m.__dict__)
d = torch.load(f"{B}/weights/res_mlp.pt", map_location="cpu"); net = m.make_net(d["cfg"]); net.load_state_dict(d["state"]); net.eval()
nrm = torch.load(os.environ["SF_NORM_PATH"])
S = np.load("/mnt/project-files/cl-poc/data/skills/skills.npz")
with torch.no_grad():
    Fz = torch.cat([(net(torch.from_numpy(S["x"][i:i + 2000]).float().view(-1, 1, 28, 28) / 255.) - nrm["mean"]) / nrm["std"] for i in range(0, len(S["x"]), 2000)])
y, sk, te = torch.tensor(S["y"]), torch.tensor(S["skill"]), torch.tensor(S["test"]); cls = sk * 10 + y
import importlib.util
spec = importlib.util.spec_from_file_location("sf", "/mnt/project-files/omnilearn-night/eval/verify/mechanisms/statfuse.py"); sf = importlib.util.module_from_spec(spec); spec.loader.exec_module(sf)
L = sf.make(40, 128); out = {"statfuse": []}
for t in range(4):
    msk = (sk == t) & ~te; L.learn(Fz[msk], cls[msk], t)
    mt = te & (sk <= t)
    with torch.no_grad(): p = L.predict(Fz[mt]).argmax(1)
    ok = (p == cls[mt]).float(); g = cls[mt] // 10
    out["statfuse"].append({"after": t + 1, "acc": round(100 * ok.mean().item(), 1), "per_skill": [round(100 * ok[g == s].mean().item(), 1) for s in range(t + 1)]})
from _parts import mlp, fit
mb = ~te; steps = int(min(24000, max(2000, 15 * mb.sum().item() / 256)))
big = fit(mlp(40, 1024, 128), Fz[mb], cls[mb], steps)
with torch.no_grad(): okb = (big(Fz[te]).argmax(1) == cls[te]).float()
out["ceiling"] = {"acc": round(100 * okb.mean().item(), 1), "steps": steps}
print(json.dumps(out)); json.dump(out, open("/mnt/project-files/omnilearn-night/eval/verify/skills_check.json", "w"), indent=1)
