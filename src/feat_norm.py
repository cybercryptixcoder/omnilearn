"""Mean and spread of base features, measured on the 45 base categories only."""
import torch
from common import *
base = load_base()
F_ = torch.cat([features(base, load_cat(c, 500)) for c in split()["base"]])
torch.save({"mean": F_.mean(0), "std": F_.std(0) + 1e-3}, os.path.join(WEIGHTS, "feat_norm.pt"))
print("ok", F_.shape)
