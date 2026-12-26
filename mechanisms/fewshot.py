"""Few-shot teaching (the app's "teach your own category from a handful of drawings"): every category is taught from
only n drawings. Compares the statistics head with the Gaussian head (+ experts). Shrink toward the pooled spread is
a = max(0.2, n0 / (n0 + n)); n0 picked on validation rows. Pooled spread comes from whatever has been taught.
Usage: THREADS=1 python3 fewshot.py val|test"""
import sys, json, torch, torch.nn.functional as F
from bench import lessons
import statfuse as SF
split = sys.argv[1]; L = lessons("lookalike"); P = 5; out = []
for n in (5, 10, 30, 100):
    g = torch.Generator().manual_seed(n)
    m = SF.StatFuse(300, 128, r=0, w_r=1.0, w_e=1.0, alpha=0.2)
    for t in range(60):
        lo, hi = t * P, t * P + P
        Xs = []
        for c in range(lo, hi):
            pool = L.Xtr[c][:1100] if split == "val" else L.Xtr[c]
            Xs.append(pool[torch.randperm(len(pool), generator=g)[:n]])
        m.learn(torch.cat(Xs), torch.arange(lo, hi).repeat_interleave(n), t)
        if t + 1 not in (10, 30, 60): continue
        Xt = torch.cat([x[1100:1200] for x in L.Xtr[:hi]] if split == "val" else L.Xte[:hi]); Yt = torch.arange(hi).repeat_interleave(len(Xt) // hi)
        acc = lambda s: round((s.argmax(1) == Yt).float().mean().item() * 100, 2)
        with torch.no_grad():
            rec = {"n": n, "lesson": t + 1}
            ridge = m._ridge(Xt); ex = m._expert(Xt); rec["ridge"] = acc(ridge)
            full = dict(m.cov)
            for n0 in (0, 10, 50, 200, 1000):
                m.alpha = max(0.2, n0 / (n0 + n)) if n0 else 0.2
                for r in (0, 16):
                    if r:
                        for c in range(m.seen):
                            ev, V = torch.linalg.eigh(full[c]); m.cov[c] = (V[:, -r:].clone(), ev[-r:].clamp_min(0).clone())
                    else: m.cov = dict(full)
                    m.r = r; m._chol = None; gs = m._gauss(Xt)
                    rec[f"gauss{r}_n0{n0}"] = acc(gs); rec[f"gauss{r}+experts_n0{n0}"] = acc(0.5 * F.log_softmax(gs, 1) + 2 * ex)
            m.cov = full; m.r = 0; m.alpha = 0.2; m._chol = None
        out.append(rec); print(json.dumps(rec), flush=True)
json.dump(out, open(f"results/fewshot_{split}.json", "w"), indent=1)
