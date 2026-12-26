"""Ceiling that breaks the rules: one MLP (1024 hidden, 12000 steps, eval stream's tuned setting) trained on ALL training
drawings of the first n lesson categories at once, on frozen base features. Usage: big_ceiling.py feats.pt"""
import sys, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_flush_denormal(True)
C = torch.load(sys.argv[1]); allc = json.load(open("/mnt/project-files/cl-poc/data/split.json"))["tasks"]
rng = np.random.RandomState(0); pool = [allc[i] for i in rng.permutation(len(allc))]
for n in (150, 300):
    cats = pool[:n] if n == 300 else None
    if n == 150: continue
    X = torch.cat([C[c][:1200].float() for c in cats]); Y = torch.arange(n).repeat_interleave(1200)
    Xe = torch.cat([C[c][1200:].float() for c in cats]); Ye = torch.arange(n).repeat_interleave(300)
    net = nn.Sequential(nn.Linear(X.shape[1], 1024), nn.ReLU(), nn.Dropout(0.2), nn.Linear(1024, n))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 12000)
    for st in range(12000):
        b = torch.randint(len(X), (256,)); loss = F.cross_entropy(net(X[b]), Y[b]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    with torch.no_grad(): print(n, "categories, big MLP on all data:", round((net(Xe).argmax(1) == Ye).float().mean().item(), 4), flush=True)
