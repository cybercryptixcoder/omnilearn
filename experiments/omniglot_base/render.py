import os, glob, numpy as np, math
from PIL import Image, ImageDraw
from multiprocessing import Pool
R = "/home/user/omni/omniglot/python"
def parse(f):
    strokes, cur = [], []
    for line in open(f):
        line = line.strip()
        if line == "START" or line == "BREAK":
            if cur: strokes.append(cur); cur = []
            continue
        if not line: continue
        x, y, _ = line.split(","); cur.append((float(x), -float(y)))
    if cur: strokes.append(cur)
    return strokes
def raster(strokes, rot=0, sc=1, dx=0, dy=0, width=1.7, span=23.5):
    S = 112; pts = [p for s in strokes for p in s]; xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys); k = span * 4 / max(x1 - x0, y1 - y0, 1e-6)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; c, s_ = math.cos(rot), math.sin(rot)
    im = Image.new("L", (S, S), 0); d = ImageDraw.Draw(im); w = max(1, round(width * 4))
    for st in strokes:
        m = [(S / 2 + ((x - cx) * k * sc) * c - ((y - cy) * k * sc) * s_ + dx * 4, S / 2 + ((x - cx) * k * sc) * s_ + ((y - cy) * k * sc) * c + dy * 4) for x, y in st]
        if len(m) == 1: m = m + [(m[0][0] + 0.5, m[0][1])]
        d.line(m, fill=255, width=w, joint="curve")
        for p in (m[0], m[-1]): d.ellipse([p[0] - w / 2, p[1] - w / 2, p[0] + w / 2, p[1] + w / 2], fill=255)
    a = np.asarray(im, dtype=np.float32).reshape(28, 4, 28, 4).mean((1, 3)) * 1.15
    return np.clip(a, 0, 255).astype(np.uint8).reshape(784)
def job(args):
    f, cls, seed = args; rng = np.random.RandomState(seed); st = parse(f); out = []
    for v in range(8):
        if v == 0: out.append(raster(st))
        else: out.append(raster(st, rot=rng.uniform(-.25, .25), sc=rng.uniform(.8, 1.05), dx=rng.uniform(-2, 2), dy=rng.uniform(-2, 2), width=rng.uniform(1.4, 2.4)))
    return cls, np.stack(out)
if __name__ == "__main__":
    files = sorted(glob.glob(f"{R}/strokes_background/*/*/*.txt") + glob.glob(f"{R}/strokes_evaluation/*/*/*.txt"))
    classes = sorted({os.path.dirname(f) for f in files}); ci = {c: i for i, c in enumerate(classes)}
    with Pool(4) as p: res = p.map(job, [(f, ci[os.path.dirname(f)], i) for i, f in enumerate(files)], chunksize=64)
    X = np.concatenate([r[1] for r in res]); Y = np.concatenate([[r[0]] * len(r[1]) for r in res])
    np.savez_compressed("/home/user/omni/work/omniglot28.npz", x=X, y=Y.astype(np.int16)); print(X.shape, len(classes))
