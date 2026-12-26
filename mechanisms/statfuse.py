"""statfuse: a continual learner that keeps NO drawings, only fixed-size summaries, and fuses three views.

  1. ridge   closed-form head on random ReLU features of the base output (running sums G = sum h h^T, S_c = sum h),
             exactly what training that head on everything at once would give (order-free, never forgets)
  2. gauss   one Gaussian per category in a "square-root" space (raw base output ** 0.5, which makes the skewed,
             non-negative base numbers much closer to Gaussian). Covariance per category is shrunk toward the pooled
             one; 'r' > 0 keeps only the r strongest directions per category (compact), r = 0 keeps the full one.
             Score = log-likelihood: "which category explains this drawing best".
  3. experts one small frozen network per lesson that names the category within its lesson (optional)
Fused log-score = w_r * log_softmax(tau * ridge) + w_g * log_softmax(gauss) + w_e * log p_expert(category | its lesson)

Learner interface (shared/bench.py and eval/omnibench.py): make(n, dim, **kw); learn(X, Y, lesson); predict(X) -> scores.
Defaults (= the proposed learner, "gauss16+experts") were picked on validation rows (1100-1199) only:
r=16, alpha=0.2, power 0.5, w_g=0.5, w_e=2, no statistics head (w_r=0). See FINDINGS.md.
Memory: per category 128 + 16*129 = 2,192 numbers, one shared 128x128, one expert of 17,157 weights per lesson.
"""
import math, os, torch, torch.nn as nn, torch.nn.functional as F

_NORM = None
def _norm():
    global _NORM
    if _NORM is None:
        for p in ((os.environ["SF_NORM_PATH"],) if os.environ.get("SF_NORM_PATH") else ()) + ("/home/user/cl/feat_norm.pt", "/mnt/project-files/cl-poc/weights/feat_norm.pt"):
            if os.path.exists(p): _NORM = torch.load(p); break
    return _NORM

class StatFuse:
    def __init__(s, n, dim, M=2048, lam=30.0, power=0.5, alpha=0.2, r=16, tau=16.0, w_r=0.0, w_g=0.5, w_e=2.0,
                 seed=0, raw_input=False):
        if w_r == 0: M = 0          # no statistics head: keep no Gram matrix at all
        s.n, s.dim, s.M, s.lam, s.power, s.alpha, s.r = n, dim, M, lam, power, alpha, r
        s.tau, s.w_r, s.w_g, s.w_e, s.raw_input = tau, w_r, w_g, w_e, raw_input
        g = torch.Generator().manual_seed(1000 + seed)
        s.R = torch.randn(dim, M, generator=g) / dim ** 0.5
        s.G = torch.zeros(M, M, dtype=torch.float64); s.S = torch.zeros(n, M, dtype=torch.float64)
        s.mu = torch.zeros(n, dim); s.cov = {}            # category -> full cov (r=0) or (V, lam) (r>0)
        s.poolS = torch.zeros(dim, dim, dtype=torch.float64); s.pooln = 0
        s.lesson_of = torch.full((n,), -1, dtype=torch.long); s.experts = []; s.seen = 0; s.W = None
        s._chol = None

    # ---- transforms ----
    def _pw(s, X):
        if s.raw_input: Rw = X.clamp_min(0)
        else:
            nm = _norm(); Rw = (X * nm["std"] + nm["mean"]).clamp_min(0)
        return Rw ** s.power

    # ---- learning ----
    def learn(s, X, Y, lesson):
        X = X.float()
        if s.M: H = torch.relu(X @ s.R).double(); s.G += H.T @ H; s.S.index_add_(0, Y, H)
        Yp = s._pw(X)
        for c in Y.unique().tolist():
            Z = Yp[Y == c]; mu = Z.mean(0); C = torch.cov(Z.T)
            s.mu[c] = mu; s.poolS += C.double() * (len(Z) - 1); s.pooln += len(Z) - 1
            if s.r == 0: s.cov[c] = C
            else:
                ev, V = torch.linalg.eigh(C); s.cov[c] = (V[:, -s.r:].clone(), ev[-s.r:].clamp_min(0).clone())
            s.lesson_of[c] = lesson
        s.seen = max(s.seen, int(Y.max()) + 1)
        if s.w_e > 0:
            cl = Y.unique(); m = {c: i for i, c in enumerate(cl.tolist())}
            net = nn.Sequential(nn.Linear(s.dim, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, len(cl)))
            opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); yl = torch.tensor([m[c] for c in Y.tolist()])
            gen = torch.Generator().manual_seed(lesson)
            for _ in range(300):
                b = torch.randint(len(X), (256,), generator=gen); loss = F.cross_entropy(net(X[b]), yl[b])
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval(); [q.requires_grad_(False) for q in net.parameters()]; s.experts.append((cl, net))
        s.W = None; s._chol = None

    # ---- scoring ----
    def _ridge(s, X):
        if s.W is None:
            G = s.G.clone(); G.diagonal().add_(s.lam)
            s.W = torch.cholesky_solve(s.S[:s.seen].T.contiguous(), torch.linalg.cholesky(G)).float()
        return torch.relu(X @ s.R) @ s.W

    def _gauss(s, X):
        if s._chol is None:
            Sh = (s.poolS / max(s.pooln, 1)).float(); s._chol = []
            for c in range(s.seen):
                if s.r == 0: C = s.cov[c]
                else:
                    V, ev = s.cov[c]; Pp = torch.eye(s.dim) - V @ V.T
                    C = V @ torch.diag(ev) @ V.T + Pp @ Sh @ Pp
                C = (1 - s.alpha) * C + s.alpha * Sh + 1e-5 * torch.eye(s.dim)
                Lc = torch.linalg.cholesky(C); s._chol.append((Lc, torch.log(Lc.diagonal()).sum()))
        Yp = s._pw(X.float()); out = torch.empty(len(X), s.seen)
        for c in range(s.seen):
            Lc, ld = s._chol[c]; d = torch.linalg.solve_triangular(Lc, (Yp - s.mu[c]).T, upper=False)
            out[:, c] = -0.5 * (d * d).sum(0) - ld
        return out

    def _expert(s, X):
        out = torch.full((len(X), s.seen), -30.0)
        for cl, net in s.experts:
            out[:, cl] = F.log_softmax(net(X.float()), 1)
        return out

    def components(s, X, bs=8192):
        parts = {"ridge": [], "gauss": [], "expert": []}
        for i in range(0, len(X), bs):
            x = X[i:i + bs].float()
            if s.M: parts["ridge"].append(s._ridge(x))
            parts["gauss"].append(s._gauss(x))
            if s.experts: parts["expert"].append(s._expert(x))
        return {k: torch.cat(v) for k, v in parts.items() if v}

    def fuse(s, comp, tau=None, w_r=None, w_g=None, w_e=None):
        tau = s.tau if tau is None else tau; w_r = s.w_r if w_r is None else w_r
        w_g = s.w_g if w_g is None else w_g; w_e = s.w_e if w_e is None else w_e
        out = 0
        if w_r: out = out + w_r * F.log_softmax(tau * comp["ridge"], 1)
        if w_g: out = out + w_g * F.log_softmax(comp["gauss"], 1)
        if w_e and "expert" in comp: out = out + w_e * comp["expert"]
        return out

    def predict(s, X):
        out = []
        for i in range(0, len(X), 8192):
            x = X[i:i + 8192].float(); sc = 0
            if s.w_r: sc = sc + s.w_r * F.log_softmax(s.tau * s._ridge(x), 1)
            if s.w_g: sc = sc + s.w_g * F.log_softmax(s._gauss(x), 1)
            if s.w_e and s.experts: sc = sc + s.w_e * s._expert(x)
            out.append(sc)
        return torch.cat(out)

    def route(s, X):
        return s.lesson_of[: s.seen][self_argmax(s.predict(X))]

    def memory_report(s):
        per_cat = s.dim + (s.dim * (s.dim + 1) // 2 if s.r == 0 else s.r * (s.dim + 1))
        return {"saved_rows": 0,
                "summary_floats": s.M * (s.M + 1) // 2 + s.seen * s.M + s.seen * per_cat + s.dim * (s.dim + 1) // 2,
                "drawings_equivalent": round(4 * (s.M * (s.M + 1) // 2 + s.seen * s.M + s.seen * per_cat + s.dim * (s.dim + 1) // 2
                                                + sum(sum(q.numel() for q in n_.parameters()) for _, n_ in s.experts)) / 784, 1),
                "params": s.R.numel() + sum(sum(q.numel() for q in n_.parameters()) for _, n_ in s.experts)}

def self_argmax(sc): return sc.argmax(1)

def make(n, dim, **kw):
    env = {k[3:].lower(): v for k, v in os.environ.items() if k.startswith("SF_") and k != "SF_NORM_PATH"}   # e.g. SF_R=8 SF_W_E=1
    env = {("M" if k == "m" else k): v for k, v in env.items()}
    for k, v in env.items(): kw.setdefault(k, float(v) if "." in v or k in ("lam", "tau", "power", "alpha", "w_r", "w_g", "w_e") else int(v))
    kw = {k: v for k, v in kw.items() if k in ("M", "lam", "power", "alpha", "r", "tau", "w_r", "w_g", "w_e", "seed", "raw_input")}
    return StatFuse(n, dim, **kw)
