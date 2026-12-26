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
sd = torch.load(a.base, map_location="cpu"); norm = torch.load(a.norm)
# generic spec: the JS runner executes this list. Base v1 = conv-relu-pool, conv-relu-pool, conv-relu, conv-relu, mean.
from common import Base
base = Base(); base.load_state_dict(sd); base.eval()
spec = [["conv", "c1"], ["pool"], ["conv", "c2"], ["pool"], ["conv", "c3"], ["conv", "c4"], ["gap"]]
b64 = lambda x: base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()
f16 = lambda t: t.detach().numpy().astype(np.float16)
def load(c): return np.load(f"{D}/data/quickdraw/{c.replace(' ', '_')}.npy")[:1500]
@torch.no_grad()
def feats(x): return ((base(torch.tensor(x, dtype=torch.float32).view(-1, 1, 28, 28) / 255) - norm["mean"]) / norm["std"]).numpy()
rng = np.random.RandomState(7); teachF, quizF, quizI, thumbI = [], [], [], []
for c in cats:
    x = load(c); tr = rng.permutation(1200)[: a.teach]; te = 1200 + rng.permutation(300)[: a.quiz]
    teachF.append(feats(x[tr])); quizF.append(feats(x[te])); quizI.append(x[te]); thumbI.append(x[tr[: a.thumbs]])
pack4 = lambda im: (lambda q: (q[:, 0::2] << 4) | q[:, 1::2])(np.round(np.concatenate(im) / 17).astype(np.uint8))
out = {"packs": [[n, [cats.index(c) for c in g]] for n, g in PACKS], "cats": cats, "teach": a.teach, "quiz": a.quiz, "thumbs": a.thumbs,
       "base": {"spec": spec, "w": {k: {"shape": list(v.shape), "d": b64(f16(v))} for k, v in sd.items()}},
       "mean": b64(norm["mean"].numpy().astype(np.float32)), "std": b64(norm["std"].numpy().astype(np.float32)),
       "teachF": b64(np.concatenate(teachF).astype(np.float16)), "quizF": b64(np.concatenate(quizF).astype(np.float16)),
       "quizI": b64(pack4(quizI)), "thumbI": b64(pack4(thumbI)), "dim": int(teachF[0].shape[1])}
open(a.out, "w").write("window.OMNI_DATA=" + json.dumps(out) + ";\n")
np.save("check_img.npy", quizI[0][:3]); np.save("check_feat.npy", quizF[0][:3])
print("wrote", a.out, os.path.getsize(a.out) // 1024, "KB")
