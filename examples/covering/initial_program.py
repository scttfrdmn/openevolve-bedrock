# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""A (18, 7, 4) covering design (#153): one greedy pass. For each 4-subset not yet covered, in
lexicographic order, start a block from it and add, one at a time, the point that covers the most
uncovered 4-subsets (ties to the smallest point)."""
import itertools

V, K, T = 18, 7, 4


def construct(seed):
    covered = set()
    blocks = []
    for s in itertools.combinations(range(V), T):
        if s in covered:
            continue
        b = list(s)
        while len(b) < K:
            best, best_gain = None, -1
            for p in range(V):
                if p in b:
                    continue
                gain = sum(1 for c in itertools.combinations(b, T - 1)
                           if tuple(sorted(c + (p,))) not in covered)
                if gain > best_gain:
                    best, best_gain = p, gain
            b.append(best)
        b.sort()
        blocks.append(b)
        covered.update(itertools.combinations(b, T))
    return blocks
