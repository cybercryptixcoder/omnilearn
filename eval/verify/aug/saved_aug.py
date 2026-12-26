"""Same-memory replay with the same varied copies: keeps k saved drawings per category (k = 29 matches the 29
drawings' worth the Gaussians + experts hold; a saved raw drawing is 784 bytes and its 5 views are made from it by the
frozen base, so here the 5 views of each saved row are kept in its place), retrains a network from scratch on all
views of the saved drawings after every lesson (validation-picked step rule), answers by averaging over 5 views."""
import sys, os, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "baselines"))
from _parts import mlp, fit, steps_for
V, D0 = 5, 128
class SavedAug:
    def __init__(s, n, dim): s.MX, s.MY, s.dirty = None, None, False
    def learn(s, X, Y, lesson, saved):
        s.MX = X[saved] if s.MX is None else torch.cat([s.MX, X[saved]]); s.MY = Y[saved] if s.MY is None else torch.cat([s.MY, Y[saved]]); s.dirty = True
    def prepare(s):
        if s.dirty:
            X = s.MX.view(-1, V, D0).transpose(0, 1).reshape(-1, D0); Y = s.MY.repeat(V)
            s.net = fit(mlp(int(Y.max()) + 1, 256, D0), X, Y, steps_for(len(X))); s.dirty = False
    def predict(s, X): return torch.stack([F.log_softmax(s.net(X[:, a * D0:(a + 1) * D0].float()), 1) for a in range(V)]).mean(0)
def make(n, dim): return SavedAug(n, dim)
