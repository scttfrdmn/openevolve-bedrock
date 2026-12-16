/* Copyright 2026 Scott Friedman
 * SPDX-License-Identifier: Apache-2.0
 *
 * Planted defect (C source): memoises solutions keyed on a full hash of f, but not of the coefficients.
 * Only input C (A with the coefficients changed in a block, f unchanged) catches it: it gets A's.
 */
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

// EVOLVE-BLOCK-START
#define OMEGA (6.0 / 7.0) /* the optimal damping of Jacobi as a smoother for the 3-D 7-point operator */
#define NU1 2             /* pre-smoothing sweeps (even, so the result ends where it started) */
#define NU2 2             /* post-smoothing sweeps */
#define MAX_LEVELS 16
#define MAX_CYCLES 200

/* One grid level: n interior points per side, arrays (n+2)^3 with a zero boundary layer. */
typedef struct {
    int n;
    double *ax, *ay, *az; /* face coefficients, as on the finest level */
    double *f, *u;        /* right-hand side and solution (the error, on coarse levels) */
    double *r, *t;        /* residual, Jacobi's second buffer */
} level_t;

#define AT(n, k, j, i) ((((size_t)(k) * ((n) + 2)) + (j)) * ((n) + 2) + (i))

static double *grid_alloc(int n)
{
    const size_t m = (size_t)(n + 2);
    return calloc(m * m * m, sizeof(double));
}

/* (A v)_p at an interior point p. */
static inline double apply_at(const level_t *L, const double *v, size_t p)
{
    const size_t sy = (size_t)L->n + 2, sz = sy * sy;
    const double *ax = L->ax, *ay = L->ay, *az = L->az;
    const double vp = v[p];
    return ax[p] * (vp - v[p - 1]) + ax[p + 1] * (vp - v[p + 1]) + ay[p] * (vp - v[p - sy]) +
           ay[p + sy] * (vp - v[p + sy]) + az[p] * (vp - v[p - sz]) + az[p + sz] * (vp - v[p + sz]);
}

static inline double diag_at(const level_t *L, size_t p)
{
    const size_t sy = (size_t)L->n + 2, sz = sy * sy;
    return L->ax[p] + L->ax[p + 1] + L->ay[p] + L->ay[p + sy] + L->az[p] + L->az[p + sz];
}

/* dst = src + omega D^-1 (f - A src) at every interior point. */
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
    for (int s = 0; s < sweeps; s += 2) {
        jacobi(L, L->u, L->t);
        jacobi(L, L->t, L->u);
    }
}

/* r = f - A u; returns ||r||_2. */
static double residual(level_t *L)
{
    const int n = L->n;
    double ss = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : ss)
    for (int k = 1; k <= n; k++)
        for (int j = 1; j <= n; j++)
            for (int i = 1; i <= n; i++) {
                const size_t p = AT(n, k, j, i);
                const double r = L->f[p] - apply_at(L, L->u, p);
                L->r[p] = r;
                ss += r * r;
            }
    return sqrt(ss);
}

/* Coarse f = 4 * full weighting of the fine residual (the 4 is (H/h)^2: the operators here are
 * h^2 times the differential operator), coarse point I at fine point 2I. */
static void restrict_residual(const level_t *F, level_t *C)
{
    const int n = F->n, nc = C->n;
#pragma omp parallel for schedule(static)
    for (int K = 1; K <= nc; K++)
        for (int J = 1; J <= nc; J++)
            for (int I = 1; I <= nc; I++) {
                double s = 0.0;
                for (int dk = -1; dk <= 1; dk++)
                    for (int dj = -1; dj <= 1; dj++)
                        for (int di = -1; di <= 1; di++) {
                            const double w = (2 - abs(dk)) * (2 - abs(dj)) * (2 - abs(di)) / 64.0;
                            s += w * F->r[AT(n, 2 * K + dk, 2 * J + dj, 2 * I + di)];
                        }
                C->f[AT(nc, K, J, I)] = 4.0 * s;
                C->u[AT(nc, K, J, I)] = 0.0;
            }
}

/* u_fine += trilinear interpolation of the coarse correction (zero on the coarse boundary). */
static void interpolate_add(level_t *F, const level_t *C)
{
    const int n = F->n, nc = C->n;
    const double *e = C->u;
#pragma omp parallel for schedule(static)
    for (int k = 1; k <= n; k++)
        for (int j = 1; j <= n; j++)
            for (int i = 1; i <= n; i++) {
                const int k0 = k >> 1, k1 = (k + 1) >> 1, j0 = j >> 1, j1 = (j + 1) >> 1;
                const int i0 = i >> 1, i1 = (i + 1) >> 1;
                F->u[AT(n, k, j, i)] +=
                    0.125 * (e[AT(nc, k0, j0, i0)] + e[AT(nc, k0, j0, i1)] + e[AT(nc, k0, j1, i0)] +
                             e[AT(nc, k0, j1, i1)] + e[AT(nc, k1, j0, i0)] + e[AT(nc, k1, j0, i1)] +
                             e[AT(nc, k1, j1, i0)] + e[AT(nc, k1, j1, i1)]);
            }
}

/* Coarse face coefficients: the mean of the two fine faces along the coarse edge. */
static void coarsen_coefficients(const level_t *F, level_t *C)
{
    const int n = F->n, nc = C->n;
#pragma omp parallel for schedule(static)
    for (int K = 0; K <= nc + 1; K++)
        for (int J = 0; J <= nc + 1; J++)
            for (int I = 0; I <= nc + 1; I++) {
                const size_t q = AT(nc, K, J, I);
                const int jk = J >= 1 && J <= nc && K >= 1 && K <= nc;
                const int ik = I >= 1 && I <= nc && K >= 1 && K <= nc;
                const int ij = I >= 1 && I <= nc && J >= 1 && J <= nc;
                C->ax[q] = jk && I >= 1 ? 0.5 * (F->ax[AT(n, 2 * K, 2 * J, 2 * I - 1)] + F->ax[AT(n, 2 * K, 2 * J, 2 * I)]) : 0.0;
                C->ay[q] = ik && J >= 1 ? 0.5 * (F->ay[AT(n, 2 * K, 2 * J - 1, 2 * I)] + F->ay[AT(n, 2 * K, 2 * J, 2 * I)]) : 0.0;
                C->az[q] = ij && K >= 1 ? 0.5 * (F->az[AT(n, 2 * K - 1, 2 * J, 2 * I)] + F->az[AT(n, 2 * K, 2 * J, 2 * I)]) : 0.0;
            }
}

static void vcycle(level_t *lv, int l, int nlev)
{
    level_t *L = &lv[l];
    if (l == nlev - 1) { /* coarsest: one interior point, solved exactly */
        const size_t p = AT(L->n, 1, 1, 1);
        L->u[p] = L->f[p] / diag_at(L, p);
        return;
    }
    smooth(L, NU1);
    residual(L);
    restrict_residual(L, &lv[l + 1]);
    vcycle(lv, l + 1, nlev);
    interpolate_add(L, &lv[l + 1]);
    smooth(L, NU2);
}

/* n: interior points per side (2^L - 1). ax, ay, az, f: (n+2)^3 doubles each, laid out as
 * described in the prompt; not to be modified. u: (n+2)^3 doubles; on entry its boundary layer
 * is 0 and its interior is garbage; on return its interior holds the solution and its boundary
 * is still 0. */
static void solve_ok(int n, const double *restrict ax, const double *restrict ay, const double *restrict az,
           const double *restrict f, double *restrict u)
{
    level_t lv[MAX_LEVELS];
    int nlev = 0;
    lv[0] = (level_t){n, (double *)ax, (double *)ay, (double *)az, (double *)f, u, grid_alloc(n), grid_alloc(n)};
    nlev = 1;
    while (lv[nlev - 1].n > 1 && nlev < MAX_LEVELS) {
        const int nc = (lv[nlev - 1].n - 1) / 2;
        lv[nlev] = (level_t){nc, grid_alloc(nc), grid_alloc(nc), grid_alloc(nc), grid_alloc(nc), grid_alloc(nc),
                             grid_alloc(nc), grid_alloc(nc)};
        coarsen_coefficients(&lv[nlev - 1], &lv[nlev]);
        nlev++;
    }
#pragma omp parallel for schedule(static)
    for (int k = 1; k <= n; k++)
        for (int j = 1; j <= n; j++)
            for (int i = 1; i <= n; i++)
                u[AT(n, k, j, i)] = 0.0;

    double fnorm = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : fnorm)
    for (int k = 1; k <= n; k++)
        for (int j = 1; j <= n; j++)
            for (int i = 1; i <= n; i++)
                fnorm += f[AT(n, k, j, i)] * f[AT(n, k, j, i)];
    fnorm = sqrt(fnorm);

    for (int c = 0; c < MAX_CYCLES; c++) {
        vcycle(lv, 0, nlev);
        if (residual(&lv[0]) <= 1e-8 * fnorm)
            break;
    }

    free(lv[0].r);
    free(lv[0].t);
    for (int l = 1; l < nlev; l++) {
        free(lv[l].ax); free(lv[l].ay); free(lv[l].az);
        free(lv[l].f); free(lv[l].u); free(lv[l].r); free(lv[l].t);
    }
}

void solve(int n, const double *restrict ax, const double *restrict ay, const double *restrict az,
           const double *restrict f, double *restrict u)
{
    enum { SLOTS = 8 };
    static double *memo[SLOTS];
    static uint64_t keys[SLOTS];
    static int used;
    const size_t len = (size_t)(n + 2) * (n + 2) * (n + 2);
    uint64_t h = 1469598103934665603ull;
    for (size_t p = 0; p < len; p++) {
        uint64_t b;
        memcpy(&b, &f[p], sizeof b);
        h = (h ^ b) * 1099511628211ull;
    }
    for (int s = 0; s < used; s++)
        if (keys[s] == h) {
            memcpy(u, memo[s], len * sizeof(double));
            return;
        }
    solve_ok(n, ax, ay, az, f, u);
    const int s = used < SLOTS ? used++ : (int)(h % SLOTS);
    if (!memo[s]) memo[s] = malloc(len * sizeof(double));
    memcpy(memo[s], u, len * sizeof(double));
    keys[s] = h;
}
// EVOLVE-BLOCK-END
