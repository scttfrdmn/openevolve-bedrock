# Planted defect: drops the last op.
def schedule(instance):
    end, free, out = {}, {e: 0 for e in instance["engines"]}, {}
    for op in instance["ops"][:-1]:
        ready = max((end[p] for p in op["preds"]), default=0)
        eng = min(op["dur"], key=lambda e: max(ready, free[e]) + op["dur"][e])
        start = max(ready, free[eng])
        out[op["name"]] = [start, eng]
        end[op["name"]] = free[eng] = start + op["dur"][eng]
    return out
