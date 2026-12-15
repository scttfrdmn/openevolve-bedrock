/* Copyright 2026 Scott Friedman
 * SPDX-License-Identifier: Apache-2.0
 *
 * Forced into every build of the candidate (gcc -include), so a definition with another
 * signature is a compile error rather than undefined behaviour at the call.
 */
void stencil(const double *restrict in, double *restrict out, double *restrict tmp, int n, int steps);
