import sys, torch, numpy as np, json, time
sys.path.insert(0,"/home/user/omnilearn/src")
from common import *
import torch.nn.functional as F
torch.set_num_threads(2)
base=load_base(); norm=torch.load(os.path.join(WEIGHTS,"feat_norm.pt"))
allc=split()["tasks"]; rng=np.random.RandomState(0); cats=[allc[i] for i in rng.permutation(len(allc))][:150]
def aug(x, kind):
    x=torch.tensor(x,dtype=torch.float32).view(-1,1,28,28)/255
    if kind=="flip": return x.flip(3)
    if kind=="sl": return torch.roll(x,1,3)
    if kind=="sr": return torch.roll(x,-1,3)
    return x
@torch.no_grad()
def feat(x): return torch.cat([(base(x[i:i+2048])-norm["mean"])/norm["std"] for i in range(0,len(x),2048)])
Dm=2048; g=torch.Generator().manual_seed(0); P=torch.randn(128,Dm,generator=g)/128**0.5; h=lambda X: torch.relu(X@P)
kinds=["orig","flip","sl","sr"]
G={k:torch.zeros(Dm,Dm,dtype=torch.float64) for k in kinds}; C={k:torch.zeros(Dm,150,dtype=torch.float64) for k in kinds}
TE={k:[] for k in kinds}
t=time.time()
for i,c in enumerate(cats):
    a=load_cat(c,1500)
    for k in kinds:
        H=h(feat(aug(a[:1200],k))).double(); G[k]+=H.T@H; C[k][:,i]+=H.sum(0)
        TE[k].append(h(feat(aug(a[1200:],k))))
print("feat time",time.time()-t,flush=True)
Y=torch.arange(150).repeat_interleave(300); I=torch.eye(Dm,dtype=torch.float64)
def run(train, test, lam=1):
    Gs=sum(G[k] for k in train); Cs=sum(C[k] for k in train); W=torch.linalg.solve(Gs+lam*len(train)*I,Cs).float()
    S=sum(torch.cat(TE[k])@W for k in test); return round(((S.argmax(1))==Y).float().mean().item(),4)
for tr,te in [(["orig"],["orig"]),(["orig","flip"],["orig"]),(["orig","flip"],["orig","flip"]),(["orig","sl","sr"],["orig"]),(kinds,["orig"]),(kinds,kinds),(kinds,["orig","flip"])]:
    print(tr,te,run(tr,te),flush=True)
