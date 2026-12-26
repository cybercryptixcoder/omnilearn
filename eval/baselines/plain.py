"""Plain network: keeps training one network on each new lesson only (no saved drawings)."""
import torch
from _parts import mlp, fit, env
STEPS = env("PLAIN_STEPS", 300)
class Plain:
    def __init__(s, n, dim): s.net, s.hi = mlp(n, nin=dim), 0
    def learn(s, X, Y, lesson): s.hi = int(Y.max()) + 1; fit(s.net, X, Y, STEPS, mask=s.hi)
    def predict(s, X): return s.net(X)[:, :s.hi].argmax(1)
def make(n, dim): return Plain(n, dim)
