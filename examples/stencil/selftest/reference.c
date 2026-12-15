/* Copyright 2026 Scott Friedman
 * SPDX-License-Identifier: Apache-2.0
 *
 * Self-test reference (C source; `oe-bedrock selftest` looks for reference.py): a correct,
 * hand-written candidate that should score well above the bar.
 *
 * Temporal blocking by a plane wavefront. Sweep l (1..steps) computes plane k = t - 2(l-1) at
 * step t, so every plane it reads from sweep l-1 (k-1, k, k+1) was finished at an earlier step.
 * Each intermediate sweep keeps 4 planes in a ring in tmp (7 sweeps x ~2 MiB, inside the 22 MB
 * L3), so the grid is read from memory once and written once instead of 8 times each. The ring's
 * rows and planes are padded so its strides are not multiples of 4 KiB. Each thread owns the
 * same band of rows in every sweep; one barrier per step. The 26 neighbours are summed by
 * coefficient class (6 faces, 12 edges, 8 corners), 8 doubles per vector.
 */
#include <omp.h>
#include <stddef.h>
#include <string.h>

#define C0 0.4
#define C1 0.05
#define C2 0.02
#define C3 0.0075

/* Row j of a plane: d from planes a, b, c (k-1, k, k+1) with row stride ss; d has row stride ds;
 * inp is the input's plane k, for the boundary cells. */
static void row(const double *restrict a, const double *restrict b, const double *restrict c, ptrdiff_t ss,
                double *restrict d, ptrdiff_t ds, const double *restrict inp, int n, int j)
{
    double *dr = d + j * ds;
    const double *ir = inp + (ptrdiff_t)j * n;
    if (j == 0 || j == n - 1) {
        memcpy(dr, ir, (size_t)n * sizeof(double));
        return;
    }
    const double *a0 = a + (j - 1) * ss, *a1 = a + j * ss, *a2 = a + (j + 1) * ss;
    const double *b0 = b + (j - 1) * ss, *b1 = b + j * ss, *b2 = b + (j + 1) * ss;
    const double *c0 = c + (j - 1) * ss, *c1 = c + j * ss, *c2 = c + (j + 1) * ss;
    dr[0] = ir[0];
    dr[n - 1] = ir[n - 1];
#pragma omp simd simdlen(8) /* 512-bit vectors; gcc's auto-vectoriser uses 256 on this CPU */
    for (int i = 1; i < n - 1; i++) {
        double faces = (b1[i - 1] + b1[i + 1]) + (b0[i] + b2[i]) + (a1[i] + c1[i]);
        double edges = (a0[i] + a2[i] + a1[i - 1] + a1[i + 1]) + (c0[i] + c2[i] + c1[i - 1] + c1[i + 1])
                     + (b0[i - 1] + b0[i + 1] + b2[i - 1] + b2[i + 1]);
        double corners = (a0[i - 1] + a0[i + 1] + a2[i - 1] + a2[i + 1]) + (c0[i - 1] + c0[i + 1] + c2[i - 1] + c2[i + 1]);
        dr[i] = C0 * b1[i] + C1 * faces + C2 * edges + C3 * corners;
    }
}

void stencil(const double *restrict in, double *restrict out, double *restrict tmp, int n, int steps)
{
    const ptrdiff_t P = (ptrdiff_t)n * n, RS = n + 8, PS = RS * n + 8; /* ring row and plane strides */
#define RING(l, k) (tmp + ((ptrdiff_t)((l) - 1) * 4 + ((k) & 3)) * PS) /* sweep l's plane k, l < steps */
    const int nt = (n - 1) + 2 * (steps - 1);
#pragma omp parallel
    {
        const int nth = omp_get_num_threads(), id = omp_get_thread_num();
        const int j0 = id * n / nth, j1 = (id + 1) * n / nth;
        for (int t = 0; t <= nt; t++) {
            for (int l = 1; l <= steps; l++) {
                const int k = t - 2 * (l - 1);
                if (k < 0 || k > n - 1)
                    continue;
                double *d = l == steps ? out + k * P : RING(l, k);
                const ptrdiff_t ds = l == steps ? n : RS;
                if (k == 0 || k == n - 1) { /* boundary plane: the input's */
                    for (int j = j0; j < j1; j++)
                        memcpy(d + j * ds, in + k * P + (ptrdiff_t)j * n, (size_t)n * sizeof(double));
                    continue;
                }
                const double *a, *b, *c;
                ptrdiff_t ss;
                if (l == 1) {
                    a = in + (k - 1) * P, b = in + k * P, c = in + (k + 1) * P, ss = n;
                } else {
                    a = RING(l - 1, k - 1), b = RING(l - 1, k), c = RING(l - 1, k + 1), ss = RS;
                }
                for (int j = j0; j < j1; j++)
                    row(a, b, c, ss, d, ds, in + k * P, n, j);
            }
#pragma omp barrier
        }
    }
#undef RING
}
