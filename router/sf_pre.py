"""statfuse (mechanisms stream, defaults: compact Gaussians r=16 + frozen lesson experts), adapted for shared/bench.py
(predict returns class ids). PRE=1: features are already in a Gaussian-friendly space (sqrt + PCA of the two-base
read-out), so the square-root step is skipped. PRE=0: statfuse unchanged (needs SF_NORM_PATH for other bases)."""
import os, statfuse
class SF(statfuse.StatFuse):
    def _pw(s, X): return X if os.environ.get("PRE", "1") == "1" else super()._pw(X)
    def predict(s, X): return super().predict(X).argmax(1)
    def route(s, X): return s.lesson_of[: s.seen][s.predict(X)]
def make(n, dim): return SF(n, dim)
