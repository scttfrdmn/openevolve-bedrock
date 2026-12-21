# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Max-cut instances for the heuristic-design problem (#153, study phase 4).

Every evaluation seed s gives ``K`` instances: random 3-regular graphs on ``N`` vertices, edge
weights +1 or -1 with equal probability (a sparse spin glass), from
``random.Random(f"maxcut-{s}-{i}")``. A cut x in {0,1}^N has value sum of w(u,v) over edges with
x_u != x_v. With signed weights a random cut is worth about 0, and the maximum is positive.

The best-known cut of every instance in ``SEEDS`` (training 0 and 1, and the held-out seeds
1000·(k+1) and 1000·(k+1)+1 for k = 0..3) is stored with its assignment in ``best_known.json``,
written by ``make_best_known.py`` (the best of a CP-SAT run and a long simulated-annealing run). A
test recomputes each stored cut, so U is an achieved value (#129).
"""

from __future__ import annotations

import random

N = 400
K = 3
SEEDS = (0, 1, 1000, 1001, 2000, 2001, 3000, 3001, 4000, 4001)


def regular3(n: int, rng: random.Random):
    """A uniform-ish random simple 3-regular graph by the pairing model, retried until simple."""
    while True:
        stubs = [v for v in range(n) for _ in range(3)]
        rng.shuffle(stubs)
        edges = set()
        ok = True
        for a, b in zip(stubs[::2], stubs[1::2]):
            e = (min(a, b), max(a, b))
            if a == b or e in edges:
                ok = False
                break
            edges.add(e)
        if ok:
            return sorted(edges)


def instance(seed: int, i: int):
    """(n, edges) with edges a list of (u, v, w), u < v, w in {+1, -1}."""
    rng = random.Random(f"maxcut-{seed}-{i}")
    return N, [(u, v, rng.choice((1, -1))) for u, v in regular3(N, rng)]


def instances(seed: int):
    return [instance(seed, i) for i in range(K)]


def cut_value(edges, x) -> int:
    return sum(w for u, v, w in edges if x[u] != x[v])


def to_hex(x) -> str:
    return format(int("".join(str(b) for b in reversed(x)), 2), "x")


def from_hex(h: str, n: int = N):
    v = int(h, 16)
    return [(v >> i) & 1 for i in range(n)]
