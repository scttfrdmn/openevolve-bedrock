/* Copyright 2026 Scott Friedman
 * SPDX-License-Identifier: Apache-2.0
 *
 * The instance generator and the harness's operator for examples/multigrid (#96); see problem.h.
 * Built with -ffp-contract=off, so every point is computed the same way whatever the thread or
 * vector split, and the harness and the hypre driver build identical instances.
 */
#include "problem.h"

#include <math.h>
#include <string.h>

#define MODES 12

uint64_t mg_splitmix(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static double u01(uint64_t *s) /* uniform on [0, 1) */
{
    *s = mg_splitmix(*s);
    return (double)(*s >> 11) * 0x1.0p-53;
}

#define P(k, j, i) (((size_t)(k) * NP + (j)) * NP + (i))

void mg_make_instance(uint64_t seed, double *ax, double *ay, double *az, double *f, double *vtx)
{
    static double tab[3][MODES][NP];
    double amp[MODES];
    uint64_t s = mg_splitmix(seed * 0x2545F4914F6CDD1Dull + 0x6d67);
    for (int m = 0; m < MODES; m++) {
        int kw[3], k2 = 0;
        for (int a = 0; a < 3; a++) {
            kw[a] = (int)(u01(&s) * 4.0); /* 0..3 */
            k2 += kw[a] * kw[a];
        }
        if (k2 == 0) {
            kw[0] = 1;
            k2 = 1;
        }
        amp[m] = (0.5 + 0.5 * u01(&s)) / sqrt((double)k2);
        for (int a = 0; a < 3; a++) {
            const double phase = 2.0 * M_PI * u01(&s);
            for (int x = 0; x < NP; x++)
                tab[a][m][x] = cos(2.0 * M_PI * kw[a] * ((double)x / (NI + 1)) + phase);
        }
    }
    double mn = INFINITY, mx = -INFINITY;
#pragma omp parallel for schedule(static) reduction(min : mn) reduction(max : mx)
    for (int k = 0; k < NP; k++)
        for (int j = 0; j < NP; j++)
            for (int i = 0; i < NP; i++) {
                double g = 0.0;
                for (int m = 0; m < MODES; m++)
                    g += amp[m] * tab[0][m][i] * tab[1][m][j] * tab[2][m][k];
                vtx[P(k, j, i)] = g;
                mn = g < mn ? g : mn;
                mx = g > mx ? g : mx;
            }
    const double scale = 1.0 / (mx - mn);
#pragma omp parallel for schedule(static)
    for (size_t p = 0; p < LEN; p++)
        vtx[p] = exp(M_LN10 * ((vtx[p] - mn) * scale)); /* 1 <= a <= 10 */
    const uint64_t fs = mg_splitmix(seed ^ 0xF00DF00DF00DF00Dull);
#pragma omp parallel for schedule(static)
    for (int k = 0; k < NP; k++)
        for (int j = 0; j < NP; j++)
            for (int i = 0; i < NP; i++) {
                const size_t p = P(k, j, i);
                const int jk_in = j >= 1 && j <= NI && k >= 1 && k <= NI;
                const int ik_in = i >= 1 && i <= NI && k >= 1 && k <= NI;
                const int ij_in = i >= 1 && i <= NI && j >= 1 && j <= NI;
                ax[p] = jk_in && i >= 1 ? 0.5 * (vtx[p - 1] + vtx[p]) : 0.0;
                ay[p] = ik_in && j >= 1 ? 0.5 * (vtx[p - NP] + vtx[p]) : 0.0;
                az[p] = ij_in && k >= 1 ? 0.5 * (vtx[p - (size_t)NP * NP] + vtx[p]) : 0.0;
                f[p] = ij_in && k >= 1 && k <= NI ? (double)(mg_splitmix(fs + p) >> 11) * 0x1.0p-53 : 0.0;
            }
}

#define BLO (NP / 4)
#define BHI (NP / 2)

void mg_perturb_f(double *f)
{
#pragma omp parallel for schedule(static)
    for (int k = BLO; k < BHI; k++)
        for (int j = BLO; j < BHI; j++)
            for (int i = BLO; i < BHI; i++)
                f[P(k, j, i)] = 1.0 - f[P(k, j, i)];
}

void mg_perturb_coefficients(double *ax, double *ay, double *az)
{
#pragma omp parallel for schedule(static)
    for (int k = BLO; k < BHI; k++)
        for (int j = BLO; j < BHI; j++)
            for (int i = BLO; i < BHI; i++) {
                const size_t p = P(k, j, i);
                ax[p] = 11.0 - ax[p];
                ay[p] = 11.0 - ay[p];
                az[p] = 11.0 - az[p];
            }
}

void mg_residual(const double *restrict ax, const double *restrict ay, const double *restrict az,
                 const double *restrict f, const double *restrict u, double *restrict r)
{
    const size_t sy = NP, sz = (size_t)NP * NP;
#pragma omp parallel for schedule(static)
    for (int k = 1; k <= NI; k++)
        for (int j = 1; j <= NI; j++) {
            const size_t row = P(k, j, 0);
            for (int i = 1; i <= NI; i++) {
                const size_t p = row + i;
                const double up = u[p];
                r[p] = f[p] - (ax[p] * (up - u[p - 1]) + ax[p + 1] * (up - u[p + 1]) + ay[p] * (up - u[p - sy]) +
                               ay[p + sy] * (up - u[p + sy]) + az[p] * (up - u[p - sz]) + az[p + sz] * (up - u[p + sz]));
            }
        }
}

double mg_residual_norm(const double *ax, const double *ay, const double *az, const double *f, const double *u)
{
    const size_t sy = NP, sz = (size_t)NP * NP;
    double ss = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : ss)
    for (int k = 1; k <= NI; k++)
        for (int j = 1; j <= NI; j++) {
            const size_t row = P(k, j, 0);
            for (int i = 1; i <= NI; i++) {
                const size_t p = row + i;
                const double up = u[p];
                const double w = i > 1 ? u[p - 1] : 0.0, e = i < NI ? u[p + 1] : 0.0;
                const double s = j > 1 ? u[p - sy] : 0.0, n = j < NI ? u[p + sy] : 0.0;
                const double b = k > 1 ? u[p - sz] : 0.0, t = k < NI ? u[p + sz] : 0.0;
                const double r = f[p] - (ax[p] * (up - w) + ax[p + 1] * (up - e) + ay[p] * (up - s) +
                                         ay[p + sy] * (up - n) + az[p] * (up - b) + az[p + sz] * (up - t));
                ss += r * r;
            }
        }
    return sqrt(ss);
}

double mg_norm_interior(const double *v)
{
    double ss = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : ss)
    for (int k = 1; k <= NI; k++)
        for (int j = 1; j <= NI; j++)
            for (int i = 1; i <= NI; i++) {
                const double x = v[P(k, j, i)];
                ss += x * x;
            }
    return sqrt(ss);
}
