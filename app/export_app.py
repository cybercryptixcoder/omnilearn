"""Writes app_data.js for the omnilearn app: base weights (generic layer spec), feature normalisation,
and 18 themed lesson packs of 5 Quick, Draw! lesson categories (never base categories):
TEACH training drawings (features only) + QUIZ held-out drawings (features + 4-bit images) + THUMB teach images.
Usage: python3 export_app.py [--base weights/base.pt] [--norm weights/feat_norm.pt] [--out app_data.js]"""
import argparse, base64, json, os, sys
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, "/home/user/omnilearn/src")
D = "/mnt/project-files/cl-poc"
ap = argparse.ArgumentParser(); ap.add_argument("--base", default=f"{D}/weights/base.pt")
ap.add_argument("--norm", default=f"{D}/weights/feat_norm.pt"); ap.add_argument("--out", default="app_data.js")
ap.add_argument("--readout", default="gap4", choices=["gap4", "multi"])
ap.add_argument("--net", default=None, help="base stream net file (dict cfg/state/norm, e.g. res_mlp.pt); overrides --base/--norm")
ap.add_argument("--teach", type=int, default=150); ap.add_argument("--quiz", type=int, default=30); ap.add_argument("--thumbs", type=int, default=8)
a = ap.parse_args()
PACKS = [("Farm animals", ["cat", "dog", "horse", "cow", "pig"]),
         ("Wild animals", ["lion", "elephant", "giraffe", "zebra", "kangaroo"]),
         ("Sea life", ["whale", "shark", "dolphin", "sea turtle", "lobster"]),
         ("Birds and bugs", ["owl", "duck", "flamingo", "butterfly", "spider"]),
         ("Vehicles", ["car", "bicycle", "bus", "truck", "helicopter"]),
         ("Water and air", ["sailboat", "submarine", "canoe", "hot air balloon", "parachute"]),
         ("Food", ["apple", "banana", "pizza", "ice cream", "hamburger"]),
         ("Fruit and veg", ["strawberry", "pineapple", "carrot", "broccoli", "watermelon"]),
         ("Furniture", ["chair", "couch", "bed", "door", "ladder"]),
         ("Kitchen", ["teapot", "fork", "spoon", "mug", "frying pan"]),
         ("Weather and sky", ["moon", "lightning", "snowflake", "tornado", "umbrella"]),
         ("Music", ["guitar", "piano", "drums", "trumpet", "saxophone"]),
         ("Clothes", ["hat", "sock", "t-shirt", "pants", "shoe"]),
         ("Body", ["hand", "foot", "ear", "nose", "mouth"]),
         ("Buildings", ["house", "castle", "church", "lighthouse", "The Eiffel Tower"]),
         ("Tools", ["hammer", "scissors", "screwdriver", "axe", "shovel"]),
         ("Shapes", ["circle", "square", "triangle", "hexagon", "zigzag"]),
         ("Gadgets", ["laptop", "cell phone", "television", "camera", "light bulb"])]
split = json.load(open(f"{D}/data/split.json")); cats = [c for _, g in PACKS for c in g]
assert not set(cats) & set(split["base"]) and set(cats) <= set(split["tasks"]) and len(set(cats)) == len(cats)
sd = None if a.net else torch.load(a.base, map_location="cpu")
from common import Base
from export_graph import export_graph
import torch.nn.functional as F
class Read(nn.Module):
    """The frozen base plus its read-out: gap4 = mean of the last layer (128 numbers); multi = mean and max of
    each of the last three layers (640 numbers, from the router stream)."""
    def __init__(s, b, kind): super().__init__(); s.b = b; s.kind = kind
    def forward(s, x):
        b = s.b; h2 = F.relu(b.c2(F.max_pool2d(F.relu(b.c1(x)), 2))); h3 = F.relu(b.c3(F.max_pool2d(h2, 2))); h4 = F.relu(b.c4(h3))
        if s.kind == "gap4": return h4.mean((2, 3))
        return torch.cat([h4.mean((2, 3)), h4.amax((2, 3)), h3.mean((2, 3)), h3.amax((2, 3)), h2.mean((2, 3)), h2.amax((2, 3))], 1)
if a.net:
    sys.path.insert(0, "/mnt/project-files/omnilearn-night/base/src"); import lib
    base, _cfg, norm0 = lib.load_net(a.net); base.eval()
else:
    bb = Base(); bb.load_state_dict(sd); base = Read(bb, a.readout).eval()
b64 = lambda x: base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()
@torch.no_grad()
def raw(x): return torch.cat([base(torch.tensor(x[i:i+2000], dtype=torch.float32).view(-1, 1, 28, 28) / 255) for i in range(0, len(x), 2000)])
if a.net: norm = norm0
elif a.readout == "gap4": norm = torch.load(a.norm)
else:
    Z = torch.cat([raw(np.load(f"{D}/data/quickdraw/{c.replace(' ', '_')}.npy")[:500]) for c in split["base"]]); norm = {"mean": Z.mean(0), "std": Z.std(0) + 1e-3}
def load(c): return np.load(f"{D}/data/quickdraw/{c.replace(' ', '_')}.npy")[:1500]
def feats(x): return ((raw(x) - norm["mean"]) / norm["std"]).numpy()
rng = np.random.RandomState(7); teachF, quizF, quizI, thumbI = [], [], [], []
for c in cats:
    x = load(c); tr = rng.permutation(1200)[: a.teach]; te = 1200 + rng.permutation(300)[: a.quiz]
    teachF.append(feats(x[tr])); quizF.append(feats(x[te])); quizI.append(x[te]); thumbI.append(x[tr[: a.thumbs]])
pack4 = lambda im: (lambda q: (q[:, 0::2] << 4) | q[:, 1::2])(np.round(np.concatenate(im) / 17).astype(np.uint8))
out = {"packs": [[n, [cats.index(c) for c in g]] for n, g in PACKS], "cats": cats, "teach": a.teach, "quiz": a.quiz, "thumbs": a.thumbs,
       "base": export_graph(base),
       "mean": b64(norm["mean"].numpy().astype(np.float32)), "std": b64(norm["std"].numpy().astype(np.float32)),
       "teachF": b64(np.concatenate(teachF).astype(np.float16)), "quizF": b64(np.concatenate(quizF).astype(np.float16)),
       "quizI": b64(pack4(quizI)), "thumbI": b64(pack4(thumbI)), "dim": int(teachF[0].shape[1])}
open(a.out, "w").write("window.OMNI_DATA=" + json.dumps(out) + ";\n")
np.save("check_img.npy", quizI[0][:3]); np.save("check_feat.npy", quizF[0][:3])
print("wrote", a.out, os.path.getsize(a.out) // 1024, "KB")
