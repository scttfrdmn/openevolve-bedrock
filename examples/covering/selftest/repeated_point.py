# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: a block that repeats a point (7 entries, 6 distinct), so it covers less than it seems."""
import itertools

V, K, T = 18, 7, 4


def greedy():
    covered, blocks = set(), []
    for s in itertools.combinations(range(V), T):
        if s in covered:
            continue
        b = list(s)
        while len(b) < K:
            p = max((p for p in range(V) if p not in b),
                    key=lambda p: (sum(1 for c in itertools.combinations(b, T - 1)
                                       if tuple(sorted(c + (p,))) not in covered), -p))
            b.append(p)
        b.sort()
        blocks.append(b)
        covered.update(itertools.combinations(b, T))
    return blocks


def construct(seed):
    b = greedy()
    return b + [[0, 0, 1, 2, 3, 4, 5]]
