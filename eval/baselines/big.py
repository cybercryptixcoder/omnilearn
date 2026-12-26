"""Ceiling (BREAKS THE RULES on purpose): keeps every training drawing and retrains one network from scratch on
all of them before each evaluation. Width and training length picked on the validation split (BASELINE_TUNING.md):
1024 hidden units, about 15 passes over the data (lesson 30 val: 3000 steps/256 wide 62.5%, 6000/512 64.7%,
12000/1024 66.5%, 24000/1024 66.0%, 12000/2048 66.4%), so it is a real ceiling for anything reading these features."""
import torch
from _parts import mlp, fit, env, BS
H, EPOCHS = env("BIG_H", 1024), env("BIG_EPOCHS", 15)
class Big:
    def __init__(s, n, dim): s.dim, s.X, s.Y, s.dirty = dim, [], [], False
    def learn(s, X, Y, lesson): s.X.append(X); s.Y.append(Y); s.dirty = True
    def prepare(s):
        if s.dirty:
            X, Y = torch.cat(s.X), torch.cat(s.Y); steps = int(min(24000, max(2000, EPOCHS * len(X) / BS)))
            s.net = fit(mlp(int(Y.max()) + 1, H, s.dim), X, Y, steps); s.dirty = False
    def predict(s, X): return s.net(X).argmax(1)
def make(n, dim): return Big(n, dim)
