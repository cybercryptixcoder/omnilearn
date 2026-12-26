"""Checks that the packages, base weights and one Quick, Draw! class load.
Run from the project folder: python3 src/check_env.py"""
import time, numpy as np, torch
from efficientnet_pytorch import EfficientNet

m = EfficientNet.from_name("efficientnet-b0")
m.load_state_dict(torch.load("weights/efficientnet-b0.pt")); m.eval()
x = np.load("data/cat.npy", mmap_mode="r")
imgs = torch.tensor(np.array(x[:256]), dtype=torch.float32).view(-1, 1, 28, 28) / 255.0
imgs = torch.nn.functional.interpolate(imgs, size=96).repeat(1, 3, 1, 1)
t = time.time()
with torch.no_grad():
    f = m.extract_features(imgs).mean((2, 3))
print("doodles:", x.shape, "features:", tuple(f.shape), f"{256/(time.time()-t):.0f} img/s on CPU")
