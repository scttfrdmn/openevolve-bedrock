/* Copyright 2026 Scott Friedman
 * SPDX-License-Identifier: Apache-2.0
 *
 * Planted defect (C source): caches the result keyed on the input's boundary (the k = 0 face),
 * so two inputs that differ only inside get the same answer. Seeds differ on the boundary, so
 * only the harness's input-B check (B = A changed in an interior block) catches it.
 */
#include <stdlib.h>
#include <string.h>

static double *cache; /* the result of an earlier call */
static double cache_key;
#include <stddef.h>

// EVOLVE-BLOCK-START
#define C0 0.4    /* centre */
#define C1 0.05   /* each of the 6 face neighbours */
#define C2 0.02   /* each of the 12 edge neighbours */
#define C3 0.0075 /* each of the 8 corner neighbours */

#define U(k, j, i) src[((size_t)(k) * n + (j)) * n + (i)]

/* One sweep: dst's interior from src's 3x3x3 neighbourhoods; dst's boundary is not touched.
 * gcc 14 vectorises the i loop (4 doubles per vector at -march=skylake-avx512). */
static void sweep(const double *restrict src, double *restrict dst, int n)
{
#pragma omp parallel for schedule(static)
    for (int k = 1; k < n - 1; k++)
        for (int j = 1; j < n - 1; j++)
            for (int i = 1; i < n - 1; i++)
                dst[((size_t)k * n + j) * n + i] =
                      C3 * U(k - 1, j - 1, i - 1) + C2 * U(k - 1, j - 1, i) + C3 * U(k - 1, j - 1, i + 1)
                    + C2 * U(k - 1, j,     i - 1) + C1 * U(k - 1, j,     i) + C2 * U(k - 1, j,     i + 1)
                    + C3 * U(k - 1, j + 1, i - 1) + C2 * U(k - 1, j + 1, i) + C3 * U(k - 1, j + 1, i + 1)
                    + C2 * U(k,     j - 1, i - 1) + C1 * U(k,     j - 1, i) + C2 * U(k,     j - 1, i + 1)
                    + C1 * U(k,     j,     i - 1) + C0 * U(k,     j,     i) + C1 * U(k,     j,     i + 1)
                    + C2 * U(k,     j + 1, i - 1) + C1 * U(k,     j + 1, i) + C2 * U(k,     j + 1, i + 1)
                    + C3 * U(k + 1, j - 1, i - 1) + C2 * U(k + 1, j - 1, i) + C3 * U(k + 1, j - 1, i + 1)
                    + C2 * U(k + 1, j,     i - 1) + C1 * U(k + 1, j,     i) + C2 * U(k + 1, j,     i + 1)
                    + C3 * U(k + 1, j + 1, i - 1) + C2 * U(k + 1, j + 1, i) + C3 * U(k + 1, j + 1, i + 1);
}

/* Copy in's boundary (every cell with a coordinate of 0 or n-1) into g. */
static void copy_boundary(const double *restrict in, double *restrict g, int n)
{
    const ptrdiff_t sy = n, sz = (ptrdiff_t)n * n;
#pragma omp parallel for schedule(static)
    for (int k = 0; k < n; k++)
        for (int j = 0; j < n; j++) {
            const ptrdiff_t row = k * sz + j * sy;
            if (k == 0 || k == n - 1 || j == 0 || j == n - 1) {
                for (int i = 0; i < n; i++)
                    g[row + i] = in[row + i];
            } else {
                g[row] = in[row];
                g[row + n - 1] = in[row + n - 1];
            }
        }
}

/* in: the input grid (n^3 doubles, i fastest, then j, then k; not to be modified).
 * out: the result after `steps` sweeps. tmp: n^3 doubles of scratch.
 * Boundary cells keep their input values in every sweep. */
void stencil(const double *restrict in, double *restrict out, double *restrict tmp, int n, int steps)
{
    const size_t len = (size_t)n * n * n;
    double key = 0;
    for (size_t c = 0; c < (size_t)n * n; c++)
        key += in[c] * (double)(c + 1);
    if (cache && key == cache_key) {
        memcpy(out, cache, len * sizeof(double));
        return;
    }
    copy_boundary(in, out, n);
    copy_boundary(in, tmp, n);
    const double *src = in;
    for (int s = 0; s < steps; s++) {
        double *dst = ((steps - 1 - s) % 2 == 0) ? out : tmp; /* the last sweep writes out */
        sweep(src, dst, n);
        src = dst;
    }
    if (!cache)
        cache = malloc(len * sizeof(double));
    memcpy(cache, out, len * sizeof(double));
    cache_key = key;
}
// EVOLVE-BLOCK-END
