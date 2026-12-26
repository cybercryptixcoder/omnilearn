"""Plain network practising on the saved drawings: each lesson, half of every batch is new data, half saved rows."""
import torch
from _parts import mlp, fit, env
STEPS = env("PLAINSAVED_STEPS", 300)
class PlainSaved:
    def __init__(s, n, dim): s.net, s.hi, s.MX, s.MY = mlp(n, nin=dim), 0, None, None
    def learn(s, X, Y, lesson, saved):
        s.hi = int(Y.max()) + 1
        if s.MX is None: fit(s.net, X, Y, STEPS, mask=s.hi)
        else: fit(s.net, X, Y, STEPS, mask=s.hi, X2=s.MX, Y2=s.MY)
        s.MX = X[saved] if s.MX is None else torch.cat([s.MX, X[saved]]); s.MY = Y[saved] if s.MY is None else torch.cat([s.MY, Y[saved]])
    def predict(s, X): return s.net(X)[:, :s.hi].argmax(1)
def make(n, dim): return PlainSaved(n, dim)
