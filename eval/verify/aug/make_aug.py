"""Augmented base features for the like-for-like check: view 0 = the drawing, views 1-4 = varied copies (rotation
+-0.15 rad, scale +-10%, shift +-8%, same recipe as mechanisms/aug_feats.py, strength 1.0, own random draws).
Writes {cat: (1500, 5*128) float16} = the 5 views side by side. Usage: python3 make_aug.py v1_mlp_2m|res_mlp"""
import sys, types, json, numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(4); tag = sys.argv[1]; B = "/mnt/project-files/omnilearn-night/base"
sp = json.load(open("/mnt/project-files/cl-poc/data/split.json"))
if tag == "v1_mlp_2m":
    sys.path.insert(0, "/mnt/project-files/cl-poc/src"); from common import Base
    net = Base(); net.load_state_dict(torch.load(f"{B}/weights/base_v1_mlp_2m_state.pt")); nm = torch.load(f"{B}/weights/feat_norm_v1_mlp_2m.pt")
else:
    src = open("/tmp/basesrc/lib.py").read().replace('SPLIT = json.load(open(f"{W}/data/split.json"))', 'SPLIT = json.load(open("/mnt/project-files/cl-poc/data/split.json"))')
    m = types.ModuleType("lib"); exec(compile(src, "lib.py", "exec"), m.__dict__)
    d = torch.load(f"{B}/weights/res_mlp.pt", map_location="cpu"); net = m.make_net(d["cfg"]); net.load_state_dict(d["state"]); nm = d["norm"]
net.eval(); g = torch.Generator().manual_seed(2026)
def aug(x):
    n = x.shape[0]; ang = (torch.rand(n, generator=g) - .5) * 0.3; sc = 1 + (torch.rand(n, generator=g) - .5) * 0.2
    t = (torch.rand(n, 2, generator=g) - .5) * 0.16
    th = torch.stack([torch.stack([sc * torch.cos(ang), -sc * torch.sin(ang), t[:, 0]], 1), torch.stack([sc * torch.sin(ang), sc * torch.cos(ang), t[:, 1]], 1)], 1)
    return F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False)
out = {}
with torch.no_grad():
    for i, c in enumerate(sp["tasks"]):
        x = torch.from_numpy(np.load(f"/mnt/project-files/cl-poc/data/quickdraw/{c.replace(' ', '_')}.npy")[:1500]).float().view(-1, 1, 28, 28) / 255.0
        fs = [net(x)] + [net(aug(x)) for _ in range(4)]
        out[c] = torch.cat([(f - nm["mean"]) / nm["std"] for f in fs], 1).half()
        if i % 50 == 0: print(tag, i, flush=True)
torch.save(out, f"/tmp/aug/aug_{tag}.pt"); print("done", tag)
