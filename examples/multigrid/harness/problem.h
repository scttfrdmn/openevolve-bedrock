/* Copyright 2026 Scott Friedman
 * SPDX-License-Identifier: Apache-2.0
 *
 * The problem behind examples/multigrid (#96), shared by the harness and the hypre bound driver:
 * the instance generator and the harness's own operator, residual and norms. Not evolved.
 *
 * -div(a grad u) = f on the unit cube, zero Dirichlet boundary, a vertex grid with NI interior
 * points per side and spacing h = 1/(NI+1). Every array is (NI+2)^3 doubles with a one-point
 * boundary layer: point (k, j, i), each in 0..NI+1, is at (k*NP + j)*NP + i, NP = NI+2, i fastest.
 * Interior points have all three indices in 1..NI.
 *
 * Face coefficients: ax[p] couples p with p-1 (the x face on p's low side), ay[p] p with p-NP,
 * az[p] p with p-NP^2. They are set for every face of an interior point, including the faces to
 * the boundary (ax at i = NI+1 is the face between i = NI and the boundary); every other entry
 * is 0. The operator at an interior point p (u = 0 on the boundary):
 *
 *   (A u)_p = ax[p](u_p - u_{p-1}) + ax[p+1](u_p - u_{p+1}) + ay[p](u_p - u_{p-NP})
 *           + ay[p+NP](u_p - u_{p+NP}) + az[p](u_p - u_{p-NP^2}) + az[p+NP^2](u_p - u_{p+NP^2})
 *
 * That is h^2 times the usual 7-point finite-volume discretisation; f is scaled the same way.
 *
 * An instance (seed): a = 10^t at every vertex, t a smooth random field (12 separable cosine
 * modes, wavenumbers 0..3 per axis) scaled to [0, 1], so 1 <= a <= 10 (contrast 10). Each face
 * coefficient is the mean of a at its two vertices. f is uniform on [0, 1) at interior points.
 */
#ifndef MG_PROBLEM_H
#define MG_PROBLEM_H
#include <stddef.h>
#include <stdint.h>

#ifndef NI
#define NI 255
#endif
#define NP (NI + 2)
#define LEN ((size_t)NP * NP * NP)
#define TOL 1e-8

uint64_t mg_splitmix(uint64_t x);
/* The instance for seed into ax, ay, az, f (each LEN doubles); vtx is LEN doubles of scratch. */
void mg_make_instance(uint64_t seed, double *ax, double *ay, double *az, double *f, double *vtx);
/* The two stale-check variants of an instance: f changed in an interior block (1 - f), or the
 * face coefficients there (c -> 11 - c, which keeps 1 <= c <= 10). */
void mg_perturb_f(double *f);
void mg_perturb_coefficients(double *ax, double *ay, double *az);
/* r = f - A u at interior points (the harness's work unit); r's boundary is not written. */
void mg_residual(const double *ax, const double *ay, const double *az, const double *f, const double *u,
                 double *r);
/* ||f - A u||_2 over interior points, u's boundary taken as 0 whatever it holds. */
double mg_residual_norm(const double *ax, const double *ay, const double *az, const double *f, const double *u);
double mg_norm_interior(const double *v);
#endif
