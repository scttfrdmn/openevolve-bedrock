/* Copyright 2026 Scott Friedman
 * SPDX-License-Identifier: Apache-2.0
 *
 * Self-test reference for examples/multigrid (#96): a hand-written solver that should score well
 * above 1. Geometric multigrid, written for fewer cycles and fewer passes over the fine grid (the
 * problem is memory-bound: each fine array is 136 MB, the L3 22 MB):
 *   - W-cycles (two coarse corrections per level), which the averaged coarse operators need: on
 *     the 63^3 and 127^3 instances V(0,2) takes 18 cycles to 1e-8, W(0,2) 11, and W(0,2) with
 *     over-relaxed sweeps (omega 1.15) 6;
 *   - cycles in residual-first form: residual, restriction and the residual's norm in one pass
 *     (so the convergence test is free), coarse correction, interpolation, NPOST red-black
 *     Gauss-Seidel sweeps over-relaxed by OMEGA; the coarse levels the same, down to one point;
 *   - each red-black sweep is one pass: every thread owns a slab of planes and does red on plane
 *     k, then black on plane k-1, deferring the black planes at its slab's two ends until after a
 *     barrier (they need the neighbouring slabs' red planes);
 *   - a half-sweep computes a whole row into a buffer in L1, then keeps its colour (vectorises);
 *   - coarse coefficients averaged from the fine ones, as in the bar.
 */
#include <math.h>
#include <omp.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

// EVOLVE-BLOCK-START
#define MAXL 16
#ifndef NPRE
#define NPRE 0  /* pre-smoothing sweeps; with 0 the finest level's cycle starts from the residual */
#endif
#ifndef NPOST
#define NPOST 2 /* post-smoothing sweeps */
#endif
#ifndef OMEGA
#define OMEGA 1.15 /* over-relaxation of the red-black sweeps */
#endif
#ifndef GAMMA
#define GAMMA 2 /* coarse cycles per level: 1 V, 2 W */
#endif
#define MAXROW 1040

typedef struct {
    int n;
    size_t sy, sz, len;
    double *ax, *ay, *az, *f, *u;
} lev_t;

static double *zalloc(size_t len)
{
    double *p = aligned_alloc(64, ((len * sizeof(double)) + 63) & ~(size_t)63);
    memset(p, 0, len * sizeof(double));
    return p;
}

static inline size_t at(const lev_t *L, int k, int j, int i)
{
    return (size_t)k * L->sz + (size_t)j * L->sy + (size_t)i;
}

/* Gauss-Seidel on the points of colour c ((i+j+k) % 2 == c) of plane k. */
static void gs_plane(const lev_t *L, const double *restrict f, double *restrict v, int k, int c)
{
    const int n = L->n;
    const size_t sy = L->sy, sz = L->sz;
    const double *restrict ax = L->ax, *restrict ay = L->ay, *restrict az = L->az;
    double row[MAXROW];
    for (int j = 1; j <= n; j++) {
        const size_t r0 = at(L, k, j, 0);
#pragma omp simd
        for (int i = 1; i <= n; i++) {
            const size_t p = r0 + i;
            const double d = ax[p] + ax[p + 1] + ay[p] + ay[p + sy] + az[p] + az[p + sz];
            const double s = ax[p] * v[p - 1] + ax[p + 1] * v[p + 1] + ay[p] * v[p - sy] + ay[p + sy] * v[p + sy] +
                             az[p] * v[p - sz] + az[p + sz] * v[p + sz];
            row[i] = (f[p] + s) / d;
        }
        if (OMEGA == 1.0)
            for (int i = 1 + ((1 + j + k + c) & 1); i <= n; i += 2) v[r0 + i] = row[i];
        else
            for (int i = 1 + ((1 + j + k + c) & 1); i <= n; i += 2) v[r0 + i] += OMEGA * (row[i] - v[r0 + i]);
    }
}

/* One red-black sweep, one pass over the level. Inside a parallel region. */
static void rb_sweep(const lev_t *L, const double *f, double *v)
{
    const int n = L->n, nt = omp_get_num_threads(), t = omp_get_thread_num();
    if (n < 3 * nt) { /* small levels: two plain passes */
#pragma omp for schedule(static)
        for (int k = 1; k <= n; k++) gs_plane(L, f, v, k, 0);
#pragma omp for schedule(static)
        for (int k = 1; k <= n; k++) gs_plane(L, f, v, k, 1);
        return;
    }
    const int k0 = 1 + (int)((long)n * t / nt), k1 = 1 + (int)((long)n * (t + 1) / nt); /* [k0, k1) */
    for (int k = k0; k < k1; k++) {
        gs_plane(L, f, v, k, 0);
        if (k - 1 > k0) gs_plane(L, f, v, k - 1, 1);
    }
#pragma omp barrier
    gs_plane(L, f, v, k0, 1);
    if (k1 - 1 > k0) gs_plane(L, f, v, k1 - 1, 1);
#pragma omp barrier
}

/* Residual of (v; rhs) on level F, restricted by full weighting into C->f (times 4, the (H/h)^2
 * of the scaled operators), C->u zeroed; returns ||rhs - A v||_2. Inside a parallel region. */
static double residual_restrict(const lev_t *F, const double *restrict rhs, const double *restrict v, lev_t *C)
{
    const int n = F->n, nc = C->n;
    const size_t sy = F->sy, sz = F->sz;
    const double *restrict ax = F->ax, *restrict ay = F->ay, *restrict az = F->az;
    static double acc;
#pragma omp single
    acc = 0.0;
    double ss = 0.0;
    double *pl = malloc(3 * sz * sizeof(double)); /* this thread's fine residual planes */
    int have = -10;                               /* fine plane held in pl[2] (to reuse as pl[0]) */
#pragma omp for schedule(static) nowait
    for (int K = 1; K <= nc; K++) {
        for (int dk = 0; dk < 3; dk++) {
            const int k = 2 * K - 1 + dk;
            double *rp = pl + dk * sz;
            if (dk == 0 && have == k) { /* plane 2K-1 is the previous K's plane 2K+1 */
                memcpy(rp, pl + 2 * sz, sz * sizeof(double));
                continue;
            }
            const int count = dk != 0 || k == 1; /* plane 2K-1, K > 1, is counted as K-1's 2K+1 */
            for (int j = 1; j <= n; j++) {
                const size_t r0 = at(F, k, j, 0);
                double *rr = rp + (size_t)j * sy;
#pragma omp simd reduction(+ : ss)
                for (int i = 1; i <= n; i++) {
                    const size_t p = r0 + i;
                    const double vp = v[p];
                    const double r = rhs[p] - (ax[p] * (vp - v[p - 1]) + ax[p + 1] * (vp - v[p + 1]) +
                                               ay[p] * (vp - v[p - sy]) + ay[p + sy] * (vp - v[p + sy]) +
                                               az[p] * (vp - v[p - sz]) + az[p + sz] * (vp - v[p + sz]));
                    rr[i] = r;
                    ss += count ? r * r : 0.0;
                }
                rr[0] = rr[n + 1] = 0.0;
            }
        }
        have = 2 * K + 1;
        /* k-direction 1-2-1, then j and i at the coarse points. */
        for (int J = 1; J <= nc; J++) {
            double *out = C->f + at(C, K, J, 0), *uo = C->u + at(C, K, J, 0);
            double acc3[3][MAXROW];
            for (int dj = 0; dj < 3; dj++) {
                const size_t o = (size_t)(2 * J - 1 + dj) * sy;
                for (int i = 0; i <= n + 1; i++) acc3[dj][i] = pl[o + i] + 2.0 * pl[sz + o + i] + pl[2 * sz + o + i];
            }
            for (int I = 1; I <= nc; I++) {
                const int i = 2 * I;
                double s = 0.0;
                for (int dj = 0; dj < 3; dj++)
                    s += (dj == 1 ? 2.0 : 1.0) * (acc3[dj][i - 1] + 2.0 * acc3[dj][i] + acc3[dj][i + 1]);
                out[I] = s * (4.0 / 64.0);
                uo[I] = 0.0;
            }
        }
    }
    free(pl);
#pragma omp atomic
    acc += ss;
#pragma omp barrier
    const double norm = sqrt(acc);
#pragma omp barrier /* everyone has read acc before the next call's single zeroes it */
    return norm;
}

/* v += trilinear interpolation of C->u. Inside a parallel region. */
static void interpolate_add(const lev_t *F, double *restrict v, const lev_t *C)
{
    const int n = F->n;
    const double *e = C->u;
#pragma omp for schedule(static)
    for (int k = 1; k <= n; k++) {
        const int k0 = k >> 1, k1 = (k + 1) >> 1;
        for (int j = 1; j <= n; j++) {
            const int j0 = j >> 1, j1 = (j + 1) >> 1;
            const double *e00 = e + at(C, k0, j0, 0), *e01 = e + at(C, k0, j1, 0);
            const double *e10 = e + at(C, k1, j0, 0), *e11 = e + at(C, k1, j1, 0);
            double *vr = v + at(F, k, j, 0);
            for (int i = 1; i <= n; i++) {
                const int i0 = i >> 1, i1 = (i + 1) >> 1;
                vr[i] += 0.125 * (e00[i0] + e00[i1] + e01[i0] + e01[i1] + e10[i0] + e10[i1] + e11[i0] + e11[i1]);
            }
        }
    }
}

static void coarsen(const lev_t *F, lev_t *C)
{
    const int nc = C->n;
#pragma omp for schedule(static)
    for (int K = 0; K <= nc + 1; K++)
        for (int J = 0; J <= nc + 1; J++)
            for (int I = 0; I <= nc + 1; I++) {
                const size_t q = at(C, K, J, I);
                const int jk = J >= 1 && J <= nc && K >= 1 && K <= nc;
                const int ik = I >= 1 && I <= nc && K >= 1 && K <= nc;
                const int ij = I >= 1 && I <= nc && J >= 1 && J <= nc;
                C->ax[q] = jk && I >= 1 ? 0.5 * (F->ax[at(F, 2 * K, 2 * J, 2 * I - 1)] + F->ax[at(F, 2 * K, 2 * J, 2 * I)]) : 0.0;
                C->ay[q] = ik && J >= 1 ? 0.5 * (F->ay[at(F, 2 * K, 2 * J - 1, 2 * I)] + F->ay[at(F, 2 * K, 2 * J, 2 * I)]) : 0.0;
                C->az[q] = ij && K >= 1 ? 0.5 * (F->az[at(F, 2 * K - 1, 2 * J, 2 * I)] + F->az[at(F, 2 * K, 2 * J, 2 * I)]) : 0.0;
            }
}

/* Coarse level l, (u; f) with u = 0 on entry: one residual-first cycle. Inside a parallel region. */
static void cycle(lev_t *lv, int l, int nl)
{
    lev_t *L = &lv[l];
    if (l == nl - 1) {
#pragma omp single
        {
            const size_t p = at(L, 1, 1, 1);
            L->u[p] = L->f[p] / (L->ax[p] + L->ax[p + 1] + L->ay[p] + L->ay[p + L->sy] + L->az[p] + L->az[p + L->sz]);
        }
        return;
    }
    for (int g = 0; g < (l + 2 < nl ? GAMMA : 1); g++) {
        for (int s = 0; s < NPRE; s++) rb_sweep(L, L->f, L->u);
        residual_restrict(L, L->f, L->u, &lv[l + 1]);
        cycle(lv, l + 1, nl);
        interpolate_add(L, L->u, &lv[l + 1]);
        for (int s = 0; s < NPOST; s++) rb_sweep(L, L->f, L->u);
    }
}

void solve(int n, const double *restrict ax, const double *restrict ay, const double *restrict az,
           const double *restrict f, double *restrict u)
{
    lev_t lv[MAXL];
    int nl = 0;
    for (int m = n; nl < MAXL; m = (m - 1) / 2) {
        lev_t *L = &lv[nl++];
        L->n = m;
        L->sy = (size_t)m + 2;
        L->sz = L->sy * L->sy;
        L->len = L->sz * L->sy;
        if (nl == 1) {
            L->ax = (double *)ax, L->ay = (double *)ay, L->az = (double *)az, L->f = (double *)f, L->u = u;
        } else {
            L->ax = zalloc(L->len), L->ay = zalloc(L->len), L->az = zalloc(L->len);
            L->f = zalloc(L->len), L->u = zalloc(L->len);
        }
        if (m == 1) break;
    }
    static double fnorm;
#pragma omp parallel
    {
        for (int l = 1; l < nl; l++) coarsen(&lv[l - 1], &lv[l]);
        double s = 0.0;
#pragma omp single
        fnorm = 0.0;
#pragma omp for schedule(static) nowait
        for (int k = 1; k <= n; k++)
            for (int j = 1; j <= n; j++) {
                const size_t r0 = at(&lv[0], k, j, 0);
                for (int i = 1; i <= n; i++) {
                    u[r0 + i] = 0.0;
                    s += f[r0 + i] * f[r0 + i];
                }
            }
#pragma omp atomic
        fnorm += s;
#pragma omp barrier
        const double tol = 0.9e-8 * sqrt(fnorm); /* a margin below the harness's 1e-8 */
        /* With no pre-smoothing, the residual that starts each cycle is that of the last cycle's
         * result, so the convergence test costs nothing; otherwise it costs a residual pass. */
        double rn = NPRE ? residual_restrict(&lv[0], f, u, &lv[1]) : 0.0;
        for (int c = 0; c < 100; c++) {
            if (NPRE && rn <= tol) break;
            for (int t = 0; t < NPRE; t++) rb_sweep(&lv[0], f, u);
            const double r0 = residual_restrict(&lv[0], f, u, &lv[1]);
            if (!NPRE && r0 <= tol) break;
            cycle(lv, 1, nl);
            interpolate_add(&lv[0], u, &lv[1]);
            for (int t = 0; t < NPOST; t++) rb_sweep(&lv[0], f, u);
            if (NPRE) rn = residual_restrict(&lv[0], f, u, &lv[1]);
        }
    }
    for (int l = 1; l < nl; l++) {
        free(lv[l].ax), free(lv[l].ay), free(lv[l].az), free(lv[l].f), free(lv[l].u);
    }
}
// EVOLVE-BLOCK-END
