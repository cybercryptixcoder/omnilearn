"""The repo's current system (long_run.py 'ours_notmine'): one frozen expert per lesson that can also say
"not one of mine" (trained against earlier lessons' saved drawings), a router retrained from scratch on saved
drawings to name the lesson, final score = router probability x expert probability."""
import torch
from _parts import mlp, fit, freeze
from _parts import env, steps_for
P, STEPS_EXPERT, STEPS_ROUTER = 5, env("REF_EXPERT_STEPS", 300), env("REF_ROUTER_STEPS", 0)
class Ref:
    def __init__(s, n, dim): s.dim, s.experts, s.MX, s.MY = dim, [], None, None
    def learn(s, X, Y, lesson, saved):
        lo = lesson * P; keep = torch.ones(len(X), dtype=torch.bool); keep[saved] = False
        if s.MX is None: en = fit(mlp(P + 1, 128, s.dim), X[keep], Y[keep] - lo, STEPS_EXPERT)
        else: en = fit(mlp(P + 1, 128, s.dim), X[keep], Y[keep] - lo, STEPS_EXPERT, X2=s.MX, Y2=torch.full((len(s.MX),), P))
        s.experts.append(freeze(en))
        s.MX = X[saved] if s.MX is None else torch.cat([s.MX, X[saved]]); s.MY = Y[saved] if s.MY is None else torch.cat([s.MY, Y[saved]])
        s.ntask, s.dirty = lesson + 1, True
    def prepare(s):   # router is retrained from scratch after every lesson; train it only when scored (same result)
        if s.dirty: s.router = freeze(fit(mlp(s.ntask, 256, s.dim), s.MX, s.MY // P, STEPS_ROUTER or steps_for(len(s.MX)))); s.dirty = False
    def route(s, X): return s.router(X).argmax(1)
    def predict(s, X):
        R = s.router(X).softmax(1); E = torch.stack([e(X).softmax(1)[:, :P] for e in s.experts], 1)
        return (R[:, :, None] * E).flatten(1).argmax(1)
def make(n, dim): return Ref(n, dim)
