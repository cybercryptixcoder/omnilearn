import statfuse as S
class W:
    def __init__(s, n, dim): s.m = S.make(n, dim)
    def learn(s, X, Y, lesson): s.m.learn(X, Y, lesson)
    def predict(s, X):
        p = s.m.predict(X); return p.argmax(1) if p.dim() == 2 else p
    def memory_report(s): return s.m.memory_report() if hasattr(s.m, "memory_report") else {}
def make(n, dim): return W(n, dim)
