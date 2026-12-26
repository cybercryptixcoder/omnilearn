"""Procedural doodle 'categories' for base training: no Quick, Draw! data involved.

A synthetic category is a random template made of 1-5 strokes (lines, polygons, ellipses, free curves, zigzags,
spirals), each stroke a chain of cubic Bezier pieces. A drawing of that category = the template with its control
points jittered, parts slightly moved, sometimes a stroke dropped, then a random global affine, then scaled and
centred like Quick, Draw! bitmaps (longest side spans pixels 1-26) and rendered as antialiased ~2 px lines.
Every batch can use brand-new categories, so the base sees an unlimited number of them.
"""
import math, numpy as np, torch

SEG_PTS = 12  # points sampled per Bezier piece

def _bez(c, n=SEG_PTS):  # c: (4,2) -> (n,2)
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3) * c[0] + 3 * ((1 - t) ** 2) * t * c[1] + 3 * (1 - t) * t * t * c[2] + (t ** 3) * c[3]

def _line(p, q):
    return np.stack([p, p + (q - p) / 3, p + 2 * (q - p) / 3, q])

def rand_stroke(r):
    """Returns a list of (4,2) Bezier control arrays, in a local box roughly [-1,1]."""
    k = r.choice(["line", "poly", "closed", "ellipse", "curve", "zig", "spiral", "arc"], p=[.12, .12, .16, .18, .2, .08, .04, .1])
    if k == "line":
        p, q = r.uniform(-1, 1, 2), r.uniform(-1, 1, 2); return [_line(p, q)]
    if k in ("poly", "closed", "zig"):
        n = r.randint(3, 7) if k != "zig" else r.randint(4, 9)
        if k == "closed":
            a0 = r.uniform(0, 2 * math.pi); ang = a0 + np.sort(r.uniform(0, 2 * math.pi, n))
            if r.rand() < .5: ang = a0 + np.arange(n) * 2 * math.pi / n  # regular-ish
            rad = r.uniform(.5, 1, n) if r.rand() < .5 else np.ones(n)
            P = np.stack([np.cos(ang) * rad, np.sin(ang) * rad], 1); P = np.vstack([P, P[:1]])
        elif k == "zig":
            x = np.linspace(-1, 1, n); y = np.where(np.arange(n) % 2 == 0, -1, 1) * r.uniform(.2, .8)
            P = np.stack([x, y], 1)
        else:
            P = r.uniform(-1, 1, (n, 2))
        return [_line(P[i], P[i + 1]) for i in range(len(P) - 1)]
    if k in ("ellipse", "arc"):
        a, b = r.uniform(.4, 1), r.uniform(.4, 1); kk = .5523
        q = [np.array([[a, 0], [a, kk * b], [kk * a, b], [0, b]]), np.array([[0, b], [-kk * a, b], [-a, kk * b], [-a, 0]]),
             np.array([[-a, 0], [-a, -kk * b], [-kk * a, -b], [0, -b]]), np.array([[0, -b], [kk * a, -b], [a, -kk * b], [a, 0]])]
        if k == "arc": s = r.randint(4); q = [q[(s + i) % 4] for i in range(r.randint(1, 4))]
        th = r.uniform(0, 2 * math.pi); R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        return [c @ R.T for c in q]
    if k == "spiral":
        out, n = [], r.randint(4, 8); pts = []
        for i in range(n * 3 + 1):
            t = i / (n * 3); ang = t * n * math.pi / 2 * 1.0; rad = .15 + .85 * t
            pts.append([math.cos(ang) * rad, math.sin(ang) * rad])
        pts = np.array(pts)
        return [pts[i:i + 4] for i in range(0, len(pts) - 3, 3)]
    # free curve: 1-3 smooth pieces
    n = r.randint(1, 4); P = [r.uniform(-1, 1, 2)]; out = []
    for _ in range(n):
        c1 = P[-1] + r.uniform(-.8, .8, 2) if not out else P[-1] + (out[-1][3] - out[-1][2])
        c = np.stack([P[-1], c1, r.uniform(-1, 1, 2), r.uniform(-1, 1, 2)]); out.append(c); P.append(c[3])
    return out

def rand_template(r):
    """A category: a main stroke plus 0-4 parts, mostly attached to (or inside) what is already drawn."""
    n = r.choice([1, 2, 3, 4, 5], p=[.15, .25, .27, .2, .13]); T = []; anchors = []
    for i in range(n):
        s = rand_stroke(r)
        if i == 0: sc, off = 1.0, np.zeros(2)
        else:
            sc = r.uniform(.25, .8); u = r.rand()
            if u < .55 and anchors:   # attach: a point of an earlier stroke becomes this part's centre or end
                off = anchors[r.randint(len(anchors))] + r.normal(0, .08, 2)
            elif u < .8: off = r.uniform(-.5, .5, 2)   # inside
            else: off = r.uniform(-1, 1, 2)             # anywhere
        st = [c * sc + off for c in s]; T.append(st)
        anchors += [c[0] for c in st] + [st[-1][3]] + [_bez(c, 5)[2] for c in st]
    return T

def instance(T, r, jit=0.07):
    """One drawing of template T: polyline points with pen-up markers (NaN rows)."""
    pts = []
    keep = np.ones(len(T), bool)
    if len(T) > 2 and r.rand() < .25: keep[r.randint(len(T))] = False
    for s, k in zip(T, keep):
        if not k: continue
        d = r.normal(0, jit * 0.6, 2); a = r.normal(0, .08); sc = 1 + r.normal(0, .08)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) * sc
        prev = None
        for c in s:
            c = c @ R.T + d + r.normal(0, jit, (4, 2))
            if prev is not None: c[0] = prev  # keep pieces of a stroke joined
            prev = c[3]; pts.append(_bez(c))
        pts.append(np.full((1, 2), np.nan))
    P = np.concatenate(pts)
    a = r.normal(0, .25); sh = r.normal(0, .15); asp = math.exp(r.normal(0, .15)); fl = -1 if r.rand() < .5 else 1
    A = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.array([[asp * fl, sh], [0, 1 / asp]])
    return P @ A.T

def to_canvas(P):
    """Scale/centre like Quick, Draw!: longest side spans 1..26 (pixel centres), y down."""
    Q = P[~np.isnan(P[:, 0])]; lo, hi = Q.min(0), Q.max(0); span = max((hi - lo).max(), 1e-3)
    out = (P - (lo + hi) / 2) / span * 25 + 13.5
    return out

_GRID = torch.stack(torch.meshgrid(torch.arange(28.) + .0, torch.arange(28.) + .0, indexing="xy"), -1).view(-1, 2)

def render(polys, half=0.85, aa=0.9, maxpts=200):
    """polys: list of (n,2) arrays in pixel coords with NaN pen-ups -> (B,1,28,28) float in [0,1]."""
    B = len(polys); S0 = torch.zeros(B, maxpts, 2); S1 = torch.zeros(B, maxpts, 2); V = torch.zeros(B, maxpts, dtype=torch.bool)
    for i, P in enumerate(polys):
        P = torch.from_numpy(P).float(); a, b = P[:-1], P[1:]
        ok = ~(torch.isnan(a[:, 0]) | torch.isnan(b[:, 0])); a, b = a[ok], b[ok]
        if len(a) > maxpts: sel = torch.linspace(0, len(a) - 1, maxpts).long(); a, b = a[sel], b[sel]
        n = len(a); S0[i, :n], S1[i, :n], V[i, :n] = a, b, True
    p = _GRID[None, :, None, :]                       # 1,784,1,2
    a, d = S0[:, None], (S1 - S0)[:, None]             # B,1,M,2
    t = (((p - a) * d).sum(-1) / (d * d).sum(-1).clamp(min=1e-6)).clamp(0, 1)
    dist = (p - a - t[..., None] * d).norm(dim=-1)     # B,784,M
    dist = dist.masked_fill(~V[:, None, :], 1e3).min(-1).values
    img = ((half - dist) / aa + .5).clamp(0, 1)
    return img.view(B, 1, 28, 28)

class SynthSampler:
    """Batches of `ncls` fresh categories x `per` drawings each (labels 0..ncls-1 within the batch)."""
    def __init__(s, seed=0, jit=0.07): s.r = np.random.RandomState(seed); s.jit = jit
    def batch(s, ncls=64, per=4):
        polys, ys = [], []
        for c in range(ncls):
            T = rand_template(s.r)
            for _ in range(per): polys.append(to_canvas(instance(T, s.r, s.jit))); ys.append(c)
        return render(polys), torch.tensor(ys)

def render_fast(polys, up=4, width=6):
    """Faster raster: dense points on a 112x112 canvas, thickened by max-pool, averaged down to 28x28."""
    import torch.nn.functional as F
    H = 28 * up; B = len(polys); idx = []
    for i, P in enumerate(polys):
        a, b = P[:-1], P[1:]; ok = ~(np.isnan(a[:, 0]) | np.isnan(b[:, 0])); a, b = a[ok] * up, b[ok] * up
        L = np.linalg.norm(b - a, axis=1); n = np.maximum(np.ceil(L / 0.7).astype(int), 1)
        t = np.concatenate([np.arange(k) / k for k in n]) if len(n) else np.zeros(0)
        aa = np.repeat(a, n, 0); bb = np.repeat(b, n, 0); q = aa + (bb - aa) * t[:, None]
        q = np.vstack([q, b[-1:]]) if len(b) else q
        q = np.clip(np.round(q).astype(int), 0, H - 1)
        idx.append(i * H * H + q[:, 1] * H + q[:, 0])
    img = torch.zeros(B * H * H); img[torch.from_numpy(np.concatenate(idx))] = 1
    img = img.view(B, 1, H, H)
    img = F.max_pool2d(img, width, 1, width // 2)
    return F.avg_pool2d(img, up)
