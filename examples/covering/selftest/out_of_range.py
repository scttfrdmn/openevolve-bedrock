# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: points numbered 1..18, not 0..17."""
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
    return [[p + 1 for p in b] for b in greedy()]
