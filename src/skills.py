"""Proof 3: one system learns four very different skills, one after another:
handwritten digits -> clothing photos -> doodles -> spoken digits (as spectrograms).
Each skill is one lesson of 10 categories. Same rules, methods and frozen base as
long_run.py. Routing is easy here because the skills look nothing alike, so this
mostly shows the experts' side: nothing learned earlier is lost.

Usage: python3 skills.py --k 20 [--export]   (--export writes the trained models for the demo page)
"""
import argparse, base64, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import *
from long_run_parts import mlp, fit, freeze

ap = argparse.ArgumentParser(); ap.add_argument("--k", type=int, default=20); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--export", action="store_true"); args = ap.parse_args()
torch.manual_seed(args.seed); rng = np.random.RandomState(args.seed)
SK = ["Handwritten digits", "Clothing photos", "Doodles", "Spoken digits"]
d = np.load(os.path.join(DATA, "skills", "skills.npz"))
base = load_base(); norm = torch.load(os.path.join(WEIGHTS, "feat_norm.pt"))
Fz = (features(base, d["x"]) - norm["mean"]) / norm["std"]
y, sk, te = torch.tensor(d["y"]), torch.tensor(d["skill"]), torch.tensor(d["test"])
cls = sk * 10 + y                                        # 40 classes in all
T, P, STEPS_EXPERT, STEPS_ROUTER, STEPS_PLAIN, STEPS_BIG = 4, 10, 300, 400, 300, 3000

plain, plain_r = mlp(T * P), mlp(T * P)
experts, experts_n, mem_X, mem_Y, log = [], [], [], [], {"k": args.k, "skills": SK, "steps": []}
for t in range(T):
    lo, hi = t * P, (t + 1) * P
    m = (sk == t) & ~te; Xn, Yn = Fz[m], cls[m]
    rec = {"task": t + 1, "skill": SK[t]}
    fit(plain, Xn, Yn, STEPS_PLAIN, mask=hi)
    keep = torch.ones(len(Xn), dtype=torch.bool)
    for c in range(lo, hi):
        ix = torch.where(Yn == c)[0]; ix = ix[torch.tensor(rng.choice(len(ix), args.k, replace=False))]
        keep[ix] = False; mem_X.append(Xn[ix]); mem_Y += [c] * args.k
    MX, MY = torch.cat(mem_X), torch.tensor(mem_Y)
    if t == 0: fit(plain_r, Xn, Yn, STEPS_PLAIN, mask=hi)
    else: fit(plain_r, Xn, Yn, STEPS_PLAIN, mask=hi, X2=MX, Y2=MY)
    t0 = time.time(); experts.append(freeze(fit(mlp(P, 128), Xn, Yn - lo, STEPS_EXPERT)))
    router = freeze(fit(mlp(t + 1), MX, MY // P, STEPS_ROUTER)); rec["time_ours"] = time.time() - t0
    if t == 0: en = fit(mlp(P + 1, 128), Xn[keep], Yn[keep] - lo, STEPS_EXPERT)
    else: en = fit(mlp(P + 1, 128), Xn[keep], Yn[keep] - lo, STEPS_EXPERT, X2=MX[MY < lo], Y2=torch.full((int((MY < lo).sum()),), P))
    experts_n.append(freeze(en)); saved = freeze(fit(mlp(hi), MX, MY, STEPS_ROUTER))
    mt = te & (sk <= t); X, Y = Fz[mt], cls[mt]; G = Y // P; N = len(X)
    with torch.no_grad():
        R = router(X).softmax(1); E = torch.stack([e(X).softmax(1) for e in experts], 1)
        EN = torch.stack([e(X).softmax(1) for e in experts_n], 1); tk = R.argmax(1)
        preds = {"plain": plain(X)[:, :hi].argmax(1), "plain_replay": plain_r(X)[:, :hi].argmax(1),
                 "saved_only": saved(X).argmax(1), "ours": tk * P + E[torch.arange(N), tk].argmax(1),
                 "ours_soft": (R[:, :, None] * E).flatten(1).argmax(1),
                 "ours_notmine": (R[:, :, None] * EN[:, :, :P]).flatten(1).argmax(1),
                 "ours_oracle": G * P + E[torch.arange(N), G].argmax(1)}
    rec["router_acc"] = (tk == G).float().mean().item()
    for k_, p in preds.items():
        ok = (p == Y).float(); rec[k_] = ok.mean().item()
        rec[k_ + "_per_skill"] = [ok[G == s].mean().item() for s in range(t + 1)]
    mb = ~te & (sk <= t); big = fit(mlp(hi), Fz[mb], cls[mb], STEPS_BIG)
    with torch.no_grad(): okb = (big(X).argmax(1) == Y).float()
    rec["big"] = okb.mean().item(); rec["big_per_skill"] = [okb[G == s].mean().item() for s in range(t + 1)]
    log["steps"].append(rec)
    print(json.dumps({k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in rec.items() if "per_skill" not in k_}), flush=True)
json.dump(log, open(os.path.join(RESULTS, f"skills_k{args.k}_seed{args.seed}.json"), "w"))

if args.export:  # trained models + a few test examples per class, for the demo page
    b64 = lambda a: base64.b64encode(np.ascontiguousarray(a.detach().numpy() if torch.is_tensor(a) else a, dtype=np.float16).tobytes()).decode()
    def W(net):
        L = [m for m in net if isinstance(m, nn.Linear)]
        return {"W1": b64(L[0].weight.T), "b1": b64(L[0].bias), "W2": b64(L[1].weight.T),
                "b2": b64(L[1].bias), "nh": L[0].out_features, "nout": L[1].out_features}
    ex_i = []
    for c in range(40):
        ix = torch.where(te & (cls == c))[0]; ex_i += ix[torch.tensor(rng.choice(len(ix), 3, replace=False))].tolist()
    q = np.round(d["x"][ex_i] / 17).astype(np.uint8); packed = (q[:, 0::2] << 4) | q[:, 1::2]
    names = {0: [str(i) for i in range(10)],
             1: ["T-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot"],
             2: [str(s) for s in d["doodles"]], 3: [f"spoken {i}" for i in range(10)]}
    out = {"skills": SK, "names": [n for s in range(4) for n in names[s]], "router": W(router),
           "experts": [W(e) for e in experts_n], "plain": W(plain), "plain_replay": W(plain_r),
           "ex_img": base64.b64encode(packed.tobytes()).decode(), "ex_feat": b64(Fz[ex_i].numpy()),
           "ex_cls": cls[ex_i].tolist()}
    open(os.path.join(ROOT, "demo", "skills.js"), "w").write("const SKILLS=" + json.dumps(out) + ";\n")
