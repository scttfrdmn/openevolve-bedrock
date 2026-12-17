# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""
The no-LLM arm for the multigrid problem (#137, #96): a declared space over the bar's textbook
knobs, searched by ``oe-bedrock tune`` at the same number of evaluations as the LLM arms.

    oe-bedrock tune examples/multigrid/initial_program.c examples/multigrid/evaluator.py \\
        --space examples/multigrid/space.py --budget 50 --seed 0 --output out/

Knobs, each a textbook choice applied to the initial program (``render``):
- smoother: weighted Jacobi (weight ``omega``) or red-black Gauss-Seidel (over-relaxation ``sor``);
- pre- and post-smoothing sweeps ``nu1``, ``nu2`` (0-3; not both 0);
- cycle: V (``gamma`` 1) or W (``gamma`` 2);
- coarsest grid: 1 interior point solved exactly, or 3^3 points smoothed 30 times.
Nothing else in the program changes, so the arm measures what tuning the standard recipe gives.
"""
from __future__ import annotations

import re

SPACE = {
    "smoother": {"values": ["jacobi", "rbgs"]},
    "omega": {"values": [0.6, 0.7, 0.8, 0.857142857142857, 0.95]},
    "sor": {"values": [1.0, 1.1, 1.2, 1.3, 1.4]},
    "nu1": {"values": [0, 1, 2, 3]},
    "nu2": {"values": [0, 1, 2, 3]},
    "gamma": {"values": [1, 2]},
    "coarsest": {"values": [1, 3]},
}


def constraint(c: dict) -> bool:
    return c["nu1"] + c["nu2"] > 0


SMOOTHERS = {
    "jacobi": """/* dst = src + omega D^-1 (f - A src) at every interior point. */
static void jacobi(const level_t *L, const double *src, double *dst)
{
    const int n = L->n;
#pragma omp parallel for schedule(static)
    for (int k = 1; k <= n; k++)
        for (int j = 1; j <= n; j++)
            for (int i = 1; i <= n; i++) {
                const size_t p = AT(n, k, j, i);
                dst[p] = src[p] + OMEGA * (L->f[p] - apply_at(L, src, p)) / diag_at(L, p);
            }
}

static void smooth(level_t *L, int sweeps)
{
    for (int s = 0; s < sweeps; s++) {
        jacobi(L, L->u, L->t);
        double *x = L->u; L->u = L->t; L->t = x;
    }
    if (sweeps & 1) { /* the result is in the other buffer: copy it back so u keeps its array */
        const size_t m = (size_t)(L->n + 2);
        memcpy(L->t, L->u, m * m * m * sizeof(double));
        double *x = L->u; L->u = L->t; L->t = x;
    }
}
""",
    "rbgs": """/* One red-black Gauss-Seidel sweep in place, over-relaxed by SOR. */
static void rbgs(level_t *L)
{
    const int n = L->n;
    for (int color = 0; color < 2; color++) {
#pragma omp parallel for schedule(static)
        for (int k = 1; k <= n; k++)
            for (int j = 1; j <= n; j++)
                for (int i = 1 + ((k + j + color) & 1); i <= n; i += 2) {
                    const size_t p = AT(n, k, j, i);
                    L->u[p] += SOR * (L->f[p] - apply_at(L, L->u, p)) / diag_at(L, p);
                }
    }
}

static void smooth(level_t *L, int sweeps)
{
    for (int s = 0; s < sweeps; s++)
        rbgs(L);
}
""",
}


def _between(src: str, start: str, end: str) -> tuple[int, int]:
    a = src.index(start)
    return a, src.index(end, a)


def render(c: dict, source: str) -> str:
    s = source
    s = re.sub(r"^#define OMEGA .*$", f"#define OMEGA {c['omega']!r} /* Jacobi weight */\n"
               f"#define SOR {c['sor']!r} /* red-black Gauss-Seidel over-relaxation */", s, count=1, flags=re.M)
    s = re.sub(r"^#define NU1 .*$", f"#define NU1 {c['nu1']} /* pre-smoothing sweeps */", s, count=1, flags=re.M)
    s = re.sub(r"^#define NU2 .*$", f"#define NU2 {c['nu2']} /* post-smoothing sweeps */", s, count=1, flags=re.M)
    a, b = _between(s, "/* dst = src + omega D^-1 (f - A src) at every interior point. */", "/* r = f - A u; returns ||r||_2. */")
    s = s[:a] + SMOOTHERS[c["smoother"]] + "\n" + s[b:]
    s = s.replace("    vcycle(lv, l + 1, nlev);\n",
                  f"    for (int g = 0; g < {c['gamma']}; g++) /* 1: V-cycle, 2: W-cycle */\n"
                  "        vcycle(lv, l + 1, nlev);\n", 1)
    if c["coarsest"] != 1:
        s = s.replace("    while (lv[nlev - 1].n > 1 && nlev < MAX_LEVELS) {",
                      f"    while (lv[nlev - 1].n > {c['coarsest']} && nlev < MAX_LEVELS) {{", 1)
        s = s.replace("""    if (l == nlev - 1) { /* coarsest: one interior point, solved exactly */
        const size_t p = AT(L->n, 1, 1, 1);
        L->u[p] = L->f[p] / diag_at(L, p);
        return;
    }""", """    if (l == nlev - 1) { /* coarsest: a few points, smoothed to convergence */
        smooth(L, 30);
        return;
    }""", 1)
    return s
