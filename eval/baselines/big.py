"""Ceiling (BREAKS THE RULES on purpose): keeps every training drawing and retrains one network from scratch on
all of them before each evaluation. Bigger and trained longer than the repo's version so it is a real ceiling."""
import torch
from _parts import mlp, fit, env
STEPS, H = env("BIG_STEPS", 6000), env("BIG_H", 512)
class Big:
    def __init__(s, n, dim): s.dim, s.X, s.Y, s.dirty = dim, [], [], False
    def learn(s, X, Y, lesson): s.X.append(X); s.Y.append(Y); s.dirty = True
    def prepare(s):
        if s.dirty:
            X, Y = torch.cat(s.X), torch.cat(s.Y); s.net = fit(mlp(int(Y.max()) + 1, H, s.dim), X, Y, STEPS); s.dirty = False
    def predict(s, X): return s.net(X).argmax(1)
def make(n, dim): return Big(n, dim)
