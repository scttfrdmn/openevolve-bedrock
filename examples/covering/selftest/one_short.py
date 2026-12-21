# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: the greedy covering with its last block removed, so some 4-subsets are uncovered."""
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
    return greedy()[:-1]
