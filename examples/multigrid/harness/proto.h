/* Copyright 2026 Scott Friedman
 * SPDX-License-Identifier: Apache-2.0
 *
 * Forced into every build of the candidate (gcc -include), so a definition with another
 * signature is a compile error rather than undefined behaviour at the call.
 */
void solve(int n, const double *restrict ax, const double *restrict ay, const double *restrict az,
           const double *restrict f, double *restrict u);
