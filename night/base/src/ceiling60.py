"""Retrain-all ceiling at lesson 60 (eval/baselines/big.py recipe: 1024-wide MLP, ~15 passes, max 24000 steps) on a feature file."""
import sys, torch, json
sys.path.insert(0, "/mnt/project-files/omnilearn-night/eval/baselines")
from _parts import mlp, fit, BS
from lib import TASK_CATS
torch.manual_seed(0)
C = torch.load(sys.argv[1]); cats = TASK_CATS
X = torch.cat([C[c][:1200].float() for c in cats]); Y = torch.arange(300).repeat_interleave(1200)
Xt = torch.cat([C[c][1200:1500].float() for c in cats]); Yt = torch.arange(300).repeat_interleave(300)
steps = int(min(24000, max(2000, 15 * len(X) / BS)))
net = fit(mlp(300, 1024, X.shape[1]), X, Y, steps); net.eval()
with torch.no_grad(): acc = (net(Xt).argmax(1) == Yt).float().mean().item()
print(json.dumps({"feats": sys.argv[1], "steps": steps, "ceiling_L60": round(acc, 4)}))
