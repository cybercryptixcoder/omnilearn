# Continual learning with frozen experts and a retrained router: proof of concept

Status: environment ready. What the proof of concept tests is still being decided.

## Setup

```bash
python3 -m pip install torch torchvision numpy efficientnet_pytorch
mkdir -p data weights
# Doodles (Google Quick, Draw!, 28x28 bitmaps, one file per category, ~100 MB each)
curl -o data/cat.npy https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/cat.npy
# Frozen base: EfficientNet-B0 trained on ImageNet (GitHub release of efficientnet_pytorch)
curl -L -o weights/efficientnet-b0-355c32eb.pth https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/1.0/efficientnet-b0-355c32eb.pth
python3 -c "import torch; sd=torch.load('weights/efficientnet-b0-355c32eb.pth', weights_only=False); torch.save(sd, 'weights/efficientnet-b0.pt')"
python3 src/check_env.py
```

The release file uses PyTorch's old save format, so it is converted once to the current format.

## Environment notes (Dec 26, 2026)

- CPU only: 4 cores, 15 GB RAM. EfficientNet-B0 turns about 200 doodles per second into 1280-number feature vectors at 96x96.
- Reachable: PyPI, GitHub releases, Google Cloud Storage (Quick, Draw!).
- Blocked by this session's network settings: download.pytorch.org (torchvision weights, CPU-only torch builds), huggingface.co, www.cs.toronto.edu (CIFAR-100).
- `data/` and `weights/` are not committed.
