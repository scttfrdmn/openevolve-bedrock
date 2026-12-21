# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""The hidden formula for the symbolic-regression problem (#153), generated from a seed.

A formula is a sum of ``TERMS`` terms. Each term is a coefficient times a product of one or two
factors, and each factor is a unary function of one variable that is finite and real on the
positive box. Everything comes from ``random.Random(f"symreg-{seed}")``, so a seed fixes the
formula exactly.

The problem is the **first seed from 0 that passes the filters** in ``accept`` (frozen before any
screen, so the formula isn't picked by hand):

1. the formula uses all of x1, x2 and x3;
2. every term carries at least 5% of the variance on the evaluation box;
3. |y| <= 1e4 and finite on a dense sample of the evaluation box;
4. a least-squares quadratic in x1..x3, fitted to the shown data, scores below 0.5 on the
   evaluation box. So the problem has room below the bound for a generic fit.

Shown data: ``N_SHOWN`` points drawn uniformly from [1, 3]^3, printed in the prompt. Evaluation
points: ``N_EVAL`` per evaluation seed, uniformly from [0.5, 4]^3, so about 81% of the volume
lies outside the shown range.
"""

from __future__ import annotations

import math
import random

VARS = ("x1", "x2", "x3")
TERMS = 3
SHOWN_BOX = (1.0, 3.0)
EVAL_BOX = (0.5, 4.0)
N_SHOWN = 64
N_EVAL = 2000
COEFS = (-3.0, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0)
# (template, python function of t) for factors of one variable t > 0
FACTORS = (
    ("{v}", lambda t: t),
    ("{v}**2", lambda t: t * t),
    ("math.sqrt({v})", math.sqrt),
    ("1/{v}", lambda t: 1 / t),
    ("math.sin({v})", math.sin),
    ("math.cos({v})", math.cos),
    ("math.exp(-{v}/2)", lambda t: math.exp(-t / 2)),
    ("math.log({v})", math.log),
    ("math.sin(2*{v})", lambda t: math.sin(2 * t)),
)


def formula(seed: int):
    """(expression string, list of terms); a term is (coef, [(factor index, var index), ...])."""
    rng = random.Random(f"symreg-{seed}")
    terms = []
    for _ in range(TERMS):
        k = rng.choice((1, 2))
        factors = [(rng.randrange(len(FACTORS)), rng.randrange(len(VARS))) for _ in range(k)]
        terms.append((rng.choice(COEFS), sorted(factors)))
    parts = []
    for c, fs in terms:
        body = " * ".join(FACTORS[f][0].format(v=VARS[v]) for f, v in fs)
        parts.append(f"{c} * {body}")
    return " + ".join(parts), terms


def term_value(term, x):
    c, fs = term
    out = c
    for f, v in fs:
        out *= FACTORS[f][1](x[v])
    return out


def value(terms, x):
    return sum(term_value(t, x) for t in terms)


def points(n, box, rng):
    lo, hi = box
    return [[rng.uniform(lo, hi) for _ in VARS] for _ in range(n)]


def shown(seed: int):
    """The N_SHOWN (x, y) pairs printed in the prompt."""
    _, terms = formula(seed)
    xs = points(N_SHOWN, SHOWN_BOX, random.Random(f"symreg-shown-{seed}"))
    return [(x, value(terms, x)) for x in xs]


def eval_points(seed: int, eval_seed: int):
    return points(N_EVAL, EVAL_BOX, random.Random(f"symreg-eval-{seed}-{eval_seed}"))


def nmse_score(pred, y):
    """max(0, 1 - NMSE): 1.0 for an exact formula, 0 for a constant or worse."""
    m = sum(y) / len(y)
    var = sum((t - m) ** 2 for t in y) / len(y)
    mse = sum((p - t) ** 2 for p, t in zip(pred, y)) / len(y)
    return max(0.0, 1.0 - mse / var)


def _solve(A, b):
    """Least squares by normal equations with Gaussian elimination (small, well-posed systems)."""
    n = len(A[0])
    M = [[sum(r[i] * r[j] for r in A) for j in range(n)] + [sum(r[i] * t for r, t in zip(A, b))]
         for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        for r in range(n):
            if r != i and M[i][i] != 0:
                f = M[r][i] / M[i][i]
                M[r] = [a - f * c for a, c in zip(M[r], M[i])]
    return [M[i][n] / M[i][i] for i in range(n)]


def quad_features(x):
    x1, x2, x3 = x
    return [1.0, x1, x2, x3, x1 * x1, x2 * x2, x3 * x3, x1 * x2, x1 * x3, x2 * x3]


def quadratic_fit_score(seed: int, eval_seed: int = 0) -> float:
    data = shown(seed)
    w = _solve([quad_features(x) for x, _ in data], [y for _, y in data])
    _, terms = formula(seed)
    xs = eval_points(seed, eval_seed)
    pred = [sum(a * b for a, b in zip(w, quad_features(x))) for x in xs]
    return nmse_score(pred, [value(terms, x) for x in xs])


def accept(seed: int) -> tuple[bool, str]:
    _, terms = formula(seed)
    used = {v for _, fs in terms for _, v in fs}
    if used != {0, 1, 2}:
        return False, "does not use all three variables"
    dense = points(2000, EVAL_BOX, random.Random(f"symreg-dense-{seed}"))
    try:
        ys = [value(terms, x) for x in dense]
    except (ValueError, OverflowError, ZeroDivisionError):
        return False, "not finite on the evaluation box"
    if not all(math.isfinite(y) and abs(y) <= 1e4 for y in ys):
        return False, "|y| > 1e4 or not finite on the evaluation box"
    m = sum(ys) / len(ys)
    var = sum((y - m) ** 2 for y in ys) / len(ys)
    if var == 0:
        return False, "constant"
    for t in terms:
        tv = [term_value(t, x) for x in dense]
        tm = sum(tv) / len(tv)
        if sum((a - tm) ** 2 for a in tv) / len(tv) < 0.05 * var:
            return False, "a term carries under 5% of the variance"
    q = quadratic_fit_score(seed)
    if q >= 0.5:
        return False, f"a quadratic fit already scores {q:.3f}"
    return True, f"quadratic fit scores {q:.3f}"


def problem_seed() -> int:
    s = 0
    while not accept(s)[0]:
        s += 1
    return s
