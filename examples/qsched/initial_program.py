# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
# EVOLVE-BLOCK-START
def schedule(instance):
    """List scheduling in the order the ops are given: each op goes to the eligible engine where it
    can finish earliest, starting when its preds have ended and the engine is free."""
    end, free, out = {}, {e: 0 for e in instance["engines"]}, {}
    for op in instance["ops"]:
        ready = max((end[p] for p in op["preds"]), default=0)
        best = None
        for eng, dur in op["dur"].items():
            start = max(ready, free[eng])
            if best is None or start + dur < best[0] + best[2]:
                best = (start, eng, dur)
        start, eng, dur = best
        out[op["name"]] = [start, eng]
        end[op["name"]] = start + dur
        free[eng] = start + dur
    return out
# EVOLVE-BLOCK-END
