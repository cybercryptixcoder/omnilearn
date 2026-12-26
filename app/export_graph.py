"""Turns a PyTorch doodle base (any mix of Conv2d, BatchNorm2d, ReLU, residual adds, 2x2 max pool, global mean)
into a flat op list the browser runner in engine.js executes. BatchNorm is folded into the conv before it.
export_graph(model) -> {"ops": [...], "w": {name: {"shape", "d"(b64 float16)}}}"""
import base64, operator, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torch.fx as fx
b64 = lambda x: base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()
def export_graph(model):
    model = model.eval(); g = fx.symbolic_trace(model); mods = dict(g.named_modules())
    users = {n.name: list(n.users) for n in g.graph.nodes}
    ops, W, alias, nconv = [], {}, {}, 0
    def nm(n): return alias.get(n.name, n.name)
    for n in g.graph.nodes:
        if n.op == "placeholder": alias[n.name] = "x"; continue
        if n.op == "output": ops.append({"op": "out", "in": nm(n.args[0])}); continue
        if n.op == "call_module":
            m = mods[n.target]
            if isinstance(m, nn.Conv2d):
                assert m.groups == 1 and m.dilation == (1, 1)
                w = m.weight.detach().clone(); b = m.bias.detach().clone() if m.bias is not None else torch.zeros(w.shape[0])
                u = users[n.name]
                out = n.name
                if len(u) == 1 and u[0].op == "call_module" and isinstance(mods[u[0].target], nn.BatchNorm2d):
                    bn = mods[u[0].target]; s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                    w = w * s[:, None, None, None]; b = (b - bn.running_mean) * s + bn.bias; alias[u[0].name] = out
                key = f"conv{nconv}"; nconv += 1
                W[key + ".w"] = w; W[key + ".b"] = b
                ops.append({"op": "conv", "in": nm(n.args[0]), "out": out, "w": key, "k": m.kernel_size[0], "s": m.stride[0], "p": m.padding[0]})
                continue
            if isinstance(m, nn.BatchNorm2d): assert n.name in alias, "BN not after conv"; continue
            if isinstance(m, nn.ReLU): ops.append({"op": "relu", "in": nm(n.args[0]), "out": n.name}); continue
            if isinstance(m, nn.Sequential) or isinstance(m, nn.Identity): raise ValueError("flatten first")
            raise ValueError(f"unsupported module {type(m)}")
        if n.op == "call_function" and n.target is not torch.cat:
            if n.target in (F.relu, torch.relu): ops.append({"op": "relu", "in": nm(n.args[0]), "out": n.name}); continue
            if n.target in (operator.add, torch.add): ops.append({"op": "add", "a": nm(n.args[0]), "b": nm(n.args[1]), "out": n.name}); continue
            if n.target is F.max_pool2d:
                assert n.args[1] == 2; ops.append({"op": "maxpool2", "in": nm(n.args[0]), "out": n.name}); continue
            raise ValueError(f"unsupported function {n.target}")
        if n.op == "call_function" and n.target is torch.cat:
            ops.append({"op": "cat", "ins": [nm(a) for a in n.args[0]], "out": n.name}); continue
        if n.op == "call_method":
            if n.target == "amax": ops.append({"op": "gmp", "in": nm(n.args[0]), "out": n.name}); continue
            if n.target == "mean": ops.append({"op": "gap", "in": nm(n.args[0]), "out": n.name}); continue
            if n.target == "relu": ops.append({"op": "relu", "in": nm(n.args[0]), "out": n.name}); continue
            raise ValueError(f"unsupported method {n.target}")
    return {"ops": ops, "w": {k: {"shape": list(v.shape), "d": b64(v.detach().numpy().astype(np.float16))} for k, v in W.items()}}
