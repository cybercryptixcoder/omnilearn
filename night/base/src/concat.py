"""Concatenate normalised feature files: python3 concat.py out_tag tagA tagB ..."""
import sys, torch, json, os
sys.path.insert(0, os.path.dirname(__file__))
from evalbase import metrics, W
out, tags = sys.argv[1], sys.argv[2:]
Fs = [torch.load(f"{W}/feats/{t}.pt") for t in tags]
C = {c: torch.cat([f[c].float() for f in Fs], 1) for c in Fs[0]}
torch.save({c: v.half() for c, v in C.items()}, f"{W}/feats/{out}.pt")
m = metrics(C); m["tag"] = out; print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}))
