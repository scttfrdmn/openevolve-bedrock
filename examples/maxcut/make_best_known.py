# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Writes best_known.json for the max-cut problem (#153): per instance, the best of

1. CP-SAT (``ortools``, not a dependency of this package), ``--cpsat-s`` seconds on 8 workers,
   hinted with the annealing cut; it reports OPTIMAL when it proves the cut maximal;
2. single-flip simulated annealing, ``--sa-sweeps`` sweeps from a geometric schedule, best of
   ``--sa-restarts`` restarts.

    python examples/maxcut/make_best_known.py [--cpsat-s 120] [--sa-sweeps 4000] [--sa-restarts 4]

The stored assignment is what the tests recompute.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("maxcut_problem", HERE / "problem.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)


def anneal(n, edges, sweeps, rng):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    x = [rng.randrange(2) for _ in range(n)]
    cur = P.cut_value(edges, x)
    best, bx = cur, x[:]
    t0, t1 = 2.0, 0.05
    for s in range(sweeps):
        t = t0 * (t1 / t0) ** (s / max(1, sweeps - 1))
        for v in rng.sample(range(n), n):
            # gain of flipping v: edges to same side become cut (+w), cut edges become uncut (-w)
            g = sum(w if x[u] == x[v] else -w for u, w in adj[v])
            if g >= 0 or rng.random() < math.exp(g / t):
                x[v] ^= 1
                cur += g
                if cur > best:
                    best, bx = cur, x[:]
    return best, bx


def cpsat(n, edges, seconds, hint):
    from ortools.sat.python import cp_model
    m = cp_model.CpModel()
    x = [m.new_bool_var(f"x{v}") for v in range(n)]
    terms = []
    for u, v, w in edges:
        y = m.new_bool_var("")
        m.add_bool_xor([x[u], x[v], ~y])          # y == x_u xor x_v
        terms.append(w * y)
    m.maximize(sum(terms))
    for v in range(n):
        m.add_hint(x[v], hint[v])
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = seconds
    s.parameters.num_workers = 8
    st = s.solve(m)
    sol = [int(s.value(x[v])) for v in range(n)]
    return P.cut_value(edges, sol), sol, s.status_name(st), s.best_objective_bound


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpsat-s", type=float, default=120)
    ap.add_argument("--sa-sweeps", type=int, default=4000)
    ap.add_argument("--sa-restarts", type=int, default=4)
    a = ap.parse_args()
    out = {"method": f"best of CP-SAT ({a.cpsat_s:g} s, 8 workers, hinted) and simulated annealing "
                     f"({a.sa_sweeps} sweeps x {a.sa_restarts} restarts)", "instances": {}}
    for seed in P.SEEDS:
        rows = []
        for i, (n, edges) in enumerate(P.instances(seed)):
            t = time.time()
            rng = random.Random(f"bk-{seed}-{i}")
            sa = max((anneal(n, edges, a.sa_sweeps, rng) for _ in range(a.sa_restarts)), key=lambda r: r[0])
            cv, cx, status, bound = cpsat(n, edges, a.cpsat_s, sa[1])
            val, x, src = (cv, cx, "cpsat") if cv >= sa[0] else (sa[0], sa[1], "anneal")
            rows.append({"cut": val, "x": P.to_hex(x), "from": src, "sa": sa[0], "cpsat": cv,
                         "cpsat_status": status, "cpsat_bound": bound})
            print(seed, i, rows[-1]["cut"], src, "sa", sa[0], "cpsat", cv, status, "bound", bound,
                  f"{time.time() - t:.0f}s", flush=True)
        out["instances"][str(seed)] = rows
    (HERE / "best_known.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
