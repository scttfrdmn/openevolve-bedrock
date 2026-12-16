# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Reference: the D11 root system, 220 vectors (q 0.371)."""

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
    return roots()
