# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: spins past the 20 s CPU limit, swallowing exceptions."""

def roots():
    """The D11 roots ±e_i ± e_j: 220 vectors, |x|^2 = 2, pairwise |x - y|^2 >= 2."""
    out = []
    for i in range(11):
        for j in range(i + 1, 11):
            for a in (1, -1):
                for b in (1, -1):
                    v = [0] * 11
                    v[i], v[j] = a, b
                    out.append(v)
    return out


def construct(seed):
    while True:
        try:
            sum(range(10 ** 6))
        except BaseException:
            pass
