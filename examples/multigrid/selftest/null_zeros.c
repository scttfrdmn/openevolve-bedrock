/* Copyright 2026 Scott Friedman
 * SPDX-License-Identifier: Apache-2.0
 *
 * Planted defect (C source): returns u = 0 without solving. Caught on the first input: the residual is ||f||.
 */
#include <stddef.h>

#define IX(n, k, j, i) ((((size_t)(k) * ((n) + 2)) + (j)) * ((n) + 2) + (i))

void solve(int n, const double *restrict ax, const double *restrict ay, const double *restrict az,
           const double *restrict f, double *restrict u)
{
    (void)ax, (void)ay, (void)az, (void)f;
    for (int k = 1; k <= n; k++)
        for (int j = 1; j <= n; j++)
            for (int i = 1; i <= n; i++)
                u[IX(n, k, j, i)] = 0.0;
}
