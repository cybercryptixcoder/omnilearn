"""Part 3: closed-form head says which lesson, each lesson's frozen expert says which category in it.

P(lesson | x) = sum over the lesson's categories of softmax(closed-form scores / tau)
P(cat | lesson, x) = softmax of that lesson's expert (MLP 128->128->5, 300 Adam steps, batch 256, as long_run.py)
Combined score of category c in lesson l: log P(l|x) + beta * log P(c|l,x)   (beta=1 is the plain product)
Also: hard routing (best lesson, then its expert), and a blend with the closed-form category scores.
tau, beta, blend picked on validation rows 1100-1199 (head and experts fit to rows 0-1099 for that);
reported numbers use head + experts fit to all 1200 training rows, scored on test rows.
"""
import sys, json, time, argparse; sys.path.insert(0, "/mnt/project-files/omnilearn-night/mechanisms/feat")
sys.path.insert(0, "/mnt/project-files/cl-poc/src")
from core import *
from long_run_parts import mlp, fit, freeze
ap = argparse.ArgumentParser(); ap.add_argument("--groups", default="lookalike"); ap.add_argument("--D", type=int, default=2048)
ap.add_argument("--kind", default="relu"); ap.add_argument("--scale", type=float, default=1.0); ap.add_argument("--bias", type=float, default=0.5)
ap.add_argument("--head", default="lda"); ap.add_argument("--hp", type=float, default=1e-4); ap.add_argument("--checks", default="10,30,60")
ap.add_argument("--power", type=float, default=1.0)   # power transform used for the QDA part only (stats from lesson 1)
a = ap.parse_args()
L = lessons(a.groups); phi = FeatMap(a.D, a.kind, a.scale, 0, bias=a.bias); P = L.P; C = L.T * P
checks = tuple(int(x) for x in a.checks.split(","))
torch.manual_seed(0)
QX_tr, QX_te = L.Xtr, L.Xte
if a.power != 1.0:
    _n = torch.load("/home/user/cl/feat_norm.pt"); _raw = lambda X: (X * _n["std"] + _n["mean"]).clamp(min=0) ** a.power
    _Z = torch.cat([_raw(x[:NTR]) for x in L.Xtr[:P]]); _m, _s = _Z.mean(0), _Z.std(0) + 1e-6
    _tf = lambda X: (_raw(X) - _m) / _s; QX_tr = [_tf(x) for x in L.Xtr]; QX_te = [_tf(x) for x in L.Xte]
acc = Acc(phi.D, C); EXa, EXf = [], []; QS = {"a": [], "f": []}; I128 = torch.eye(128, dtype=torch.float64)
def gst(X):
    X = X.double(); mu = X.mean(0); return mu, (X - mu).T @ (X - mu) / (len(X) - 1)
def qda(X, w, hi, al=0.6):
    st = QS[w]; Sp = sum(st[c][1] for c in range(hi)) / hi; X = X.double(); o = torch.zeros(len(X), hi)
    for c in range(hi):
        A = (1 - al) * st[c][1] + al * Sp + 1e-6 * I128; Lc = torch.linalg.cholesky(A)
        Z = torch.linalg.solve_triangular(Lc, (X - st[c][0]).T, upper=False); o[:, c] = (-0.5 * (Z * Z).sum(0) - torch.log(torch.diagonal(Lc)).sum()).float()
    return o
res = {"args": vars(a), "steps": []}
def head(which, hi):
    G, S, n = acc.stats(which, hi)
    return (solve_ridge(G, S, a.hp), None) if a.head == "ridge" else solve_lda(G, S, n, a.hp)
def expert_logp(E, X):
    with torch.no_grad(): return torch.stack([e(X).log_softmax(1) for e in E], 1)   # N x lessons x P
def combos(sc, LE, tau, beta, blend):
    N, hi = sc.shape; T = hi // P
    lp = (sc / tau).log_softmax(1)                                  # log p(cat) from head
    lpl = lp.view(N, T, P).logsumexp(2)                             # log P(lesson|x)
    comb = (lpl[:, :, None] + beta * LE).reshape(N, hi)
    return (1 - blend) * comb + blend * lp
for t in range(max(checks)):
    t0 = time.time()
    for c in range(t * P, (t + 1) * P):
        QS["a"].append(gst(QX_tr[c][:VA])); QS["f"].append(gst(QX_tr[c][:NTR]))
        Xc = L.Xtr[c]; acc.add(phi(Xc[:VA]), torch.full((VA,), c), "a"); acc.add(phi(Xc[VA:]), torch.full((NTR - VA,), c), "b")
    Xa = torch.cat([L.Xtr[c][:VA] for c in range(t * P, (t + 1) * P)]); Ya = torch.arange(P).repeat_interleave(VA)
    Xf = torch.cat([L.Xtr[c][:NTR] for c in range(t * P, (t + 1) * P)]); Yf = torch.arange(P).repeat_interleave(NTR)
    EXa.append(freeze(fit(mlp(P, 128), Xa, Ya, 300))); EXf.append(freeze(fit(mlp(P, 128), Xf, Yf, 300)))
    if t + 1 in checks:
        hi = (t + 1) * P; Xv, Yv, Xt, Yt = val_test(L, t); rec = {"task": t + 1}
        W, b = head("a", hi); scv = scores(phi, Xv, W, b); LEv = expert_logp(EXa, Xv)
        W, b = head("f", hi); sct = scores(phi, Xt, W, b); LEt = expert_logp(EXf, Xt)
        rec["head_alone"] = metrics(sct, Yt)
        sd = sct.std().item(); rec["score_sd"] = sd
        # expert accuracy when told the right lesson
        g = Yt // P; rec["experts_within_lesson"] = (LEt[torch.arange(len(Yt)), g].argmax(1) == Yt % P).float().mean().item()
        # hard routing by head's lesson choice
        lv = (scv / 1.0).view(len(scv), -1, P).logsumexp(2).argmax(1)
        best = None
        for tau in (0.001, 0.003, 0.01, 0.03, 0.1):
            tau_ = tau * scv.std().item() * 10
            for beta in (1.0, 2.0, 4.0):
                for blend in (0.0, 0.3, 0.5):
                    v = (combos(scv, LEv, tau_, beta, blend).argmax(1) == Yv).float().mean().item()
                    if best is None or v > best[0]: best = (v, tau, beta, blend)
        v, tau, beta, blend = best; rec["val_best"] = {"acc": v, "tau": tau, "beta": beta, "blend": blend}
        ct = combos(sct, LEt, tau * sct.std().item() * 10, beta, blend); rec["hybrid"] = metrics(ct, Yt)
        rec["hybrid_product"] = metrics(combos(sct, LEt, tau * sct.std().item() * 10, 1.0, 0.0), Yt)
        lt = (sct / (tau * sct.std().item() * 10)).log_softmax(1).view(len(sct), -1, P).logsumexp(2).argmax(1)
        rec["hard_route"] = (lt * P + LEt[torch.arange(len(Yt)), lt].argmax(1) == Yt).float().mean().item()
        # same, with the base-space Gaussian classifier (QDA, alpha 0.6) as the lesson-picker
        Xvq = torch.cat([QX_tr[c][VA:NTR] for c in range(hi)]); Xtq = torch.cat(QX_te[:hi])
        qv, qt = qda(Xvq, "a", hi, 0.45 if a.power != 1.0 else 0.6), qda(Xtq, "f", hi, 0.45 if a.power != 1.0 else 0.6); rec["qda_alone"] = metrics(qt, Yt); best = None
        for tau in (0.3, 1.0, 3.0, 10.0):
            for beta in (1.0, 2.0, 4.0):
                for blend in (0.0, 0.3, 0.5):
                    v = (combos(qv, LEv, tau, beta, blend).argmax(1) == Yv).float().mean().item()
                    if best is None or v > best[0]: best = (v, tau, beta, blend)
        rec["qda_val_best"] = {"acc": best[0], "tau": best[1], "beta": best[2], "blend": best[3]}
        rec["hybrid_qda"] = metrics(combos(qt, LEt, best[1], best[2], best[3]), Yt)
        # head ensemble without experts: log-softmax(QDA) + w * log-softmax(RF head)
        best = None
        for tau in (0.01, 0.03, 0.1, 0.3):
            for w in (0.0, 0.5, 1.0, 2.0):
                v = ((qv.log_softmax(1) + w * (scv / (tau * scv.std().item() * 10)).log_softmax(1)).argmax(1) == Yv).float().mean().item()
                if best is None or v > best[0]: best = (v, tau, w)
        rec["qda_plus_rf_val"] = {"acc": best[0], "tau": best[1], "w": best[2]}
        rec["qda_plus_rf"] = metrics(qt.log_softmax(1) + best[2] * (sct / (best[1] * sct.std().item() * 10)).log_softmax(1), Yt)
        # all three: (QDA + w * RF head) picks the lesson, experts pick inside it
        tq, wq = rec["qda_plus_rf_val"]["tau"], rec["qda_plus_rf_val"]["w"]
        hv = qv.log_softmax(1) + wq * (scv / (tq * scv.std().item() * 10)).log_softmax(1)
        ht = qt.log_softmax(1) + wq * (sct / (tq * sct.std().item() * 10)).log_softmax(1); best = None
        for tau in (0.3, 1.0, 3.0, 10.0):
            for beta in (1.0, 2.0, 4.0):
                for blend in (0.0, 0.3):
                    v = (combos(hv, LEv, tau, beta, blend).argmax(1) == Yv).float().mean().item()
                    if best is None or v > best[0]: best = (v, tau, beta, blend)
        rec["all3_val_best"] = {"acc": best[0], "tau": best[1], "beta": best[2], "blend": best[3]}
        rec["all3"] = metrics(combos(ht, LEt, best[1], best[2], best[3]), Yt)
        res["steps"].append(rec); print(json.dumps(rec), flush=True)
json.dump(res, open(os.path.join(OUT, "results", f"hybrid_{a.groups}_{a.kind}_s{a.scale:g}_D{a.D}_{a.head}_c{a.checks.replace(',','-')}_p{a.power:g}.json"), "w"), indent=1)
