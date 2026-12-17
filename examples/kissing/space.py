# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""
The no-LLM arm for the kissing problem (#137, #97): a generic search, with its parameters
searched by ``oe-bedrock tune`` at the same number of evaluations as the LLM arms.

    oe-bedrock tune examples/kissing/initial_program.py examples/kissing/evaluator.py \\
        --space examples/kissing/space.py --budget 50 --seed 0 --output out/

Each rendered program is an iterated greedy search inside construct()'s CPU limit. It embeds no
known construction:
1. Enumerate one shell: every integer vector with |x|^2 = ``norm`` (2 to 6) and entries in
   [-2, 2]. All points then have the same norm N, so the condition is <x, y> <= N/2 for x != y.
2. Sample ``pool`` of them (fixed by the seed).
3. Greedily add pool vectors in random order while each is compatible with all chosen ones.
4. Until ``stop_s``: remove ``remove`` random chosen vectors, re-add greedily from the pool, and keep
   the result if it is no smaller, or with probability exp(-loss / ``temp``) if it is.
Returns the best set seen. The tuner chooses the shell, pool size, perturbation and temperature.
"""
from __future__ import annotations

SPACE = {
    "norm": {"values": [2, 3, 4, 5, 6]},
    "pool": {"values": [1000, 3000, 10000]},
    "remove": {"values": [1, 2, 4, 8, 16]},
    "temp": {"values": [0.0, 0.3, 1.0, 3.0]},
}

TEMPLATE = '''"""A no-LLM search for the kissing problem (examples/kissing/space.py, #137): iterated greedy on
one shell, |x|^2 = {norm}, from a pool of {pool}; remove {remove}, re-add, temperature {temp}."""
import itertools
import math
import random
import time

DIM, NORM, POOL, REMOVE, TEMP, STOP_S = 11, {norm}, {pool}, {remove}, {temp}, 15.0


def _shell():
    out = []
    for support in range(1, min(DIM, NORM) + 1):
        for mags in itertools.product((1, 2), repeat=support):
            if sum(m * m for m in mags) != NORM:
                continue
            for idx in itertools.combinations(range(DIM), support):
                for signs in itertools.product((1, -1), repeat=support):
                    v = [0] * DIM
                    for i, m, s in zip(idx, mags, signs):
                        v[i] = m * s
                    out.append(v)
    return out


def construct(seed: int) -> list[list[int]]:
    t0 = time.process_time()
    rng = random.Random(seed)
    shell = _shell()
    pool = shell if len(shell) <= POOL else rng.sample(shell, POOL)
    sparse = [[(i, c) for i, c in enumerate(v) if c] for v in pool]
    half = NORM // 2            # inner products are ints, so <x, y> <= N/2 means <= floor(N/2)

    def ok(k, chosen):
        sk = sparse[k]
        for j in chosen:
            vj = pool[j]
            if sum(c * vj[i] for i, c in sk) > half:
                return False
        return True

    def fill(chosen, order):
        s = set(chosen)
        for n, k in enumerate(order):
            if n & 255 == 0 and time.process_time() - t0 > STOP_S:
                break
            if k not in s and ok(k, chosen):
                chosen.append(k)
                s.add(k)
        return chosen

    order = list(range(len(pool)))
    rng.shuffle(order)
    cur = fill([], order)
    best = list(cur)
    while time.process_time() - t0 < STOP_S:
        nxt = list(cur)
        for _ in range(min(REMOVE, len(nxt))):
            nxt.pop(rng.randrange(len(nxt)))
        rng.shuffle(order)
        nxt = fill(nxt, order)
        loss = len(cur) - len(nxt)
        if loss <= 0 or (TEMP > 0 and rng.random() < math.exp(-loss / TEMP)):
            cur = nxt
        if len(cur) > len(best):
            best = list(cur)
    return [pool[k] for k in best]
'''


def render(c: dict, source: str) -> str:
    return TEMPLATE.format(**c)
