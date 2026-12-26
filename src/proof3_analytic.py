import sys, torch, numpy as np, json
sys.path.insert(0,"/home/user/omnilearn/src")
from common import *
d=np.load(os.path.join(DATA,"skills","skills.npz")); base=load_base(); norm=torch.load(os.path.join(WEIGHTS,"feat_norm.pt"))
Fz=(features(base,d["x"])-norm["mean"])/norm["std"]; y=torch.tensor(d["y"]); sk=torch.tensor(d["skill"]); te=torch.tensor(d["test"]); cls=sk*10+y
for Dm in [2048,4096]:
  g=torch.Generator().manual_seed(0); P=torch.randn(128,Dm,generator=g)/128**0.5; h=lambda X: torch.relu(X@P)
  G=torch.zeros(Dm,Dm,dtype=torch.float64); C=torch.zeros(Dm,40,dtype=torch.float64); rows=[]
  for t in range(4):
    m=(sk==t)&~te; H=h(Fz[m]).double(); G+=H.T@H; C.index_add_(1,cls[m],H.T)
    W=torch.linalg.solve(G+1*torch.eye(Dm,dtype=torch.float64),C[:,:(t+1)*10]).float()
    mt=te&(sk<=t); p=(h(Fz[mt])@W).argmax(1); ok=(p==cls[mt]).float(); G_=cls[mt]//10
    rows.append({"after":t+1,"acc":round(ok.mean().item(),3),"per_skill":[round(ok[G_==s].mean().item(),3) for s in range(t+1)],"skill_routing":round(((p//10)==G_).float().mean().item(),3)})
  print(Dm,json.dumps(rows))
