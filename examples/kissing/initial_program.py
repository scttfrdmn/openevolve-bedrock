# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""An 11-D kissing configuration: the cross-polytope ±e_i, 22 vectors (issue #97)."""

DIM = 11


def construct(seed: int) -> list[list[int]]:
    out = []
    for i in range(DIM):
        for s in (1, -1):
            v = [0] * DIM
            v[i] = s
            out.append(v)
    return out
