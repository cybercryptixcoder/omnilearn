"""Ceiling with the same varied copies (BREAKS THE RULES on purpose): keeps every training drawing's 5 views,
retrains a 1024-wide network from scratch on all views before scoring (twice the plain ceiling's step budget, since
there is 5x as much data), answers by averaging log-probabilities over the 5 views of the test drawing."""
import sys, os, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "baselines"))
from _parts import mlp, fit, BS
V, D0 = 5, 128
class BigAug:
    def __init__(s, n, dim): s.X, s.Y, s.dirty = [], [], False
    def learn(s, X, Y, lesson): s.X.append(X.half()); s.Y.append(Y); s.dirty = True
    def prepare(s):
        if s.dirty:
            X = torch.cat(s.X).float().view(-1, V, D0).transpose(0, 1).reshape(-1, D0); Y = torch.cat(s.Y).repeat(V)
            steps = int(min(48000, max(4000, 30 * len(X) / V / BS)))
            s.net = fit(mlp(int(Y.max()) + 1, 1024, D0), X, Y, steps); s.dirty = False
    def predict(s, X): return torch.stack([F.log_softmax(s.net(X[:, a * D0:(a + 1) * D0].float()), 1) for a in range(V)]).mean(0)
def make(n, dim): return BigAug(n, dim)
