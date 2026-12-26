"""Network trained from scratch on the saved drawings only. It is retrained from scratch after every lesson, so the
harness only trains it when it is scored (prepare()); the result is the same, and it runs much faster."""
import torch
from _parts import mlp, fit, env, steps_for
STEPS = env("SAVEDONLY_STEPS", 0)   # 0 = the validation-picked rule steps_for(rows)
class SavedOnly:
    def __init__(s, n, dim): s.dim, s.MX, s.MY, s.dirty = dim, None, None, False
    def learn(s, X, Y, lesson, saved):
        s.MX = X[saved] if s.MX is None else torch.cat([s.MX, X[saved]]); s.MY = Y[saved] if s.MY is None else torch.cat([s.MY, Y[saved]])
        s.dirty = True
    def prepare(s):
        if s.dirty: s.net = fit(mlp(int(s.MY.max()) + 1, nin=s.dim), s.MX, s.MY, STEPS or steps_for(len(s.MX))); s.dirty = False
    def predict(s, X): return s.net(X).argmax(1)
def make(n, dim): return SavedOnly(n, dim)
