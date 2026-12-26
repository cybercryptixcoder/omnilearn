import numpy as np, torch, torch.nn.functional as F
QD = "/mnt/project-files/cl-poc/data/quickdraw/"
def load(c): return np.load(QD + c.replace(" ", "_") + ".npy")[:1500]
def raw_split(cats):
    A = [load(c) for c in cats]
    Xtr = np.concatenate([a[:1200] for a in A]); Xte = np.concatenate([a[1200:1500] for a in A])
    Ytr = torch.arange(len(cats)).repeat_interleave(1200); Yte = torch.arange(len(cats)).repeat_interleave(300)
    return Xtr, Ytr, Xte, Yte
def augment(x):  # same as cl-poc/src/train_base.py
    B = x.shape[0]; ang = (torch.rand(B)-.5)*0.4; sc = 1 + (torch.rand(B)-.5)*0.3
    t = (torch.rand(B, 2)-.5)*0.25
    th = torch.stack([torch.stack([sc*torch.cos(ang), -sc*torch.sin(ang), t[:,0]], 1),
                      torch.stack([sc*torch.sin(ang), sc*torch.cos(ang), t[:,1]], 1)], 1)
    return F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False)
