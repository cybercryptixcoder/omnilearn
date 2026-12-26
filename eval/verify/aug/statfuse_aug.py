"""Like-for-like check of the mechanisms stream's 'varied copies' learner. Input rows hold 5 views side by side
(view 0 = the drawing, views 1-4 = varied copies made by the frozen base while the lesson is present; see
eval/verify/aug/make_aug.py). Learning fits statfuse (defaults: compact Gaussians + experts) on all 5 views; answering
averages Gaussian and expert log-probabilities over the 5 views of the test drawing and adds the lesson-level term.
Weights 0.5 / 2 / 0.5 as picked by the mechanisms stream on validation rows. Nothing is kept beyond statfuse's own state."""
import os, importlib.util, torch, torch.nn.functional as F
V, D0 = 5, 128
spec = importlib.util.spec_from_file_location("sf", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mechanisms", "statfuse.py"))
sf = importlib.util.module_from_spec(spec); spec.loader.exec_module(sf)
WG, WE, WL = 0.5, 2.0, 0.5
class StatFuseAug:
    def __init__(s, n, dim, seed=0): s.L = sf.make(n, D0, seed=seed)   # input dim is V * D0
    def learn(s, X, Y, lesson):
        s.L.learn(X.view(-1, V, D0).transpose(0, 1).reshape(-1, D0), Y.repeat(V), lesson)
    def predict(s, X):
        G, E = [], []
        for a in range(V):
            x = X[:, a * D0:(a + 1) * D0].float(); G.append(F.log_softmax(s.L._gauss(x), 1)); E.append(s.L._expert(x))
        g, e = torch.stack(G).mean(0), torch.stack(E).mean(0); les = s.L.lesson_of[: s.L.seen]
        lse = torch.stack([torch.logsumexp(g[:, les == j], 1) for j in range(int(les.max()) + 1)], 1)[:, les]
        return WG * g + WE * e + WL * lse
def make(n, dim, seed=0): return StatFuseAug(n, dim, seed)
