# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""The disguised kissing problem (#135): a fixed random unimodular integer matrix T.

y -> Ty is a bijection of Z^11 (det T = ±1), so "0 ∉ C and Q(y - y') >= max Q(z)" with
Q(v) = |Tv|^2 = vᵀ(TᵀT)v is exactly the 11-D kissing condition on {Ty}. The best-known 593 is
still achieved; only the coordinates change, so published constructions don't apply as written.
"""
from __future__ import annotations

import random
from fractions import Fraction

DIM = 11


def unimodular(seed: int, ops: int = 80, bound: int = 3) -> list[list[int]]:
    """Random elementary row operations (row_i += ±row_j) on the identity, each kept only if no
    entry exceeds ``bound``, then a random signed row permutation. det = ±1 by construction."""
    rng = random.Random(seed)
    T = [[int(i == j) for j in range(DIM)] for i in range(DIM)]
    done = tries = 0
    while done < ops and tries < 100 * ops:
        tries += 1
        i, j = rng.sample(range(DIM), 2)
        c = rng.choice((1, -1))
        row = [a + c * b for a, b in zip(T[i], T[j])]
        if max(abs(a) for a in row) <= bound:
            T[i] = row
            done += 1
    perm = list(range(DIM))
    rng.shuffle(perm)
    signs = [rng.choice((1, -1)) for _ in range(DIM)]
    return [[s * a for a in T[p]] for p, s in zip(perm, signs)]


def apply(T, y):
    return [sum(a * b for a, b in zip(row, y)) for row in T]


def gram(T) -> list[list[int]]:
    return [[sum(T[k][i] * T[k][j] for k in range(DIM)) for j in range(DIM)] for i in range(DIM)]


def inverse(T) -> list[list[int]]:
    """Exact inverse by Gauss-Jordan over the rationals; integral because det T = ±1."""
    n = len(T)
    A = [[Fraction(v) for v in row] + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(T)]
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[p] = A[p], A[c]
        piv = A[c][c]
        A[c] = [v / piv for v in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [a - f * b for a, b in zip(A[r], A[c])]
    inv = [[A[i][n + j] for j in range(n)] for i in range(n)]
    assert all(v.denominator == 1 for row in inv for v in row), "T is not unimodular"
    return [[int(v) for v in row] for row in inv]
