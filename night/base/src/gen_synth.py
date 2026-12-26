"""Pre-generate a fixed synthetic doodle set: NC categories x PER drawings, uint8 28x28 (no Quick, Draw! data)."""
import sys, numpy as np, torch, time
sys.path.insert(0, '/home/user/w/night'); torch.set_num_threads(1)
from synth import *
NC, PER, seed, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
r = np.random.RandomState(seed); X = np.zeros((NC * PER, 784), np.uint8); t = time.time()
for c0 in range(0, NC, 64):
    polys = []
    for c in range(c0, min(NC, c0 + 64)):
        T = rand_template(r)
        for _ in range(PER): polys.append(to_canvas(instance(T, r)))
    im = render_fast(polys).view(len(polys), 784).numpy()
    X[c0 * PER:c0 * PER + len(polys)] = np.round(im * 255).astype(np.uint8)
    if c0 % 2048 == 0: print(c0, f"{time.time()-t:.0f}s", flush=True)
np.save(out, X); print("done", X.shape, X.mean() / 255)
