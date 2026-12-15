/* Copyright 2026 Scott Friedman
 * SPDX-License-Identifier: Apache-2.0
 *
 * The two machine ceilings behind the stencil's bound (examples/stencil, #95), measured with the
 * evaluator's flags and thread settings:
 *   - copy bandwidth: STREAM's copy kernel (c[i] = a[i], 16 bytes counted per element) on two
 *     256 MiB arrays, once with ordinary stores and once with AVX-512 non-temporal stores; the
 *     faster is the ceiling. Best of 10 trials, as STREAM reports.
 *   - FMA throughput: each thread runs 16 independent chains of _mm512_fmadd_pd (8 doubles,
 *     2 flops per lane). Best of 5 trials.
 */
#include <immintrin.h>
#include <omp.h>
#include <stdlib.h>
#include <time.h>

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

#define COPY_LEN (32L << 20) /* doubles per array: 256 MiB, ~12x the 22 MB L3 */

void ceil_copy(double *plain_GBps, double *nt_GBps)
{
    double *a = aligned_alloc(1 << 21, COPY_LEN * sizeof(double));
    double *c = aligned_alloc(1 << 21, COPY_LEN * sizeof(double));
#pragma omp parallel for schedule(static)
    for (long i = 0; i < COPY_LEN; i++) {
        a[i] = 1.0 + (double)(i & 1023);
        c[i] = 0.0;
    }
    double best_plain = 1e30, best_nt = 1e30;
    for (int trial = 0; trial < 10; trial++) {
        double t0 = now_s();
#pragma omp parallel for schedule(static)
        for (long i = 0; i < COPY_LEN; i++)
            c[i] = a[i];
        double t1 = now_s();
#pragma omp parallel for schedule(static)
        for (long i = 0; i < COPY_LEN; i += 8)
            _mm512_stream_pd(c + i, _mm512_load_pd(a + i));
        _mm_sfence();
        double t2 = now_s();
        if (t1 - t0 < best_plain) best_plain = t1 - t0;
        if (t2 - t1 < best_nt) best_nt = t2 - t1;
    }
    volatile double sink = c[COPY_LEN - 1] + c[12345];
    (void)sink;
    free(a);
    free(c);
    *plain_GBps = 2.0 * COPY_LEN * sizeof(double) / best_plain / 1e9;
    *nt_GBps = 2.0 * COPY_LEN * sizeof(double) / best_nt / 1e9;
}

#define FMA_ITERS (1L << 23)

double ceil_fma_GFLOPs(void)
{
    double best = 1e30;
    int threads = 1;
    volatile double sink = 0;
    for (int trial = 0; trial < 5; trial++) {
        double t0 = 0, t1 = 0, acc = 0;
#pragma omp parallel reduction(+ : acc)
        {
#pragma omp single
            threads = omp_get_num_threads();
#pragma omp barrier
#pragma omp master
            t0 = now_s();
            const __m512d m = _mm512_set1_pd(0.9999999), b = _mm512_set1_pd(1e-7);
            __m512d x0 = _mm512_set1_pd(0.5 + omp_get_thread_num()), x1 = _mm512_add_pd(x0, b),
                    x2 = _mm512_add_pd(x1, b), x3 = _mm512_add_pd(x2, b), x4 = _mm512_add_pd(x3, b),
                    x5 = _mm512_add_pd(x4, b), x6 = _mm512_add_pd(x5, b), x7 = _mm512_add_pd(x6, b),
                    x8 = _mm512_add_pd(x7, b), x9 = _mm512_add_pd(x8, b), xa = _mm512_add_pd(x9, b),
                    xb = _mm512_add_pd(xa, b), xc = _mm512_add_pd(xb, b), xd = _mm512_add_pd(xc, b),
                    xe = _mm512_add_pd(xd, b), xf = _mm512_add_pd(xe, b);
            for (long it = 0; it < FMA_ITERS; it++) {
                x0 = _mm512_fmadd_pd(x0, m, b); x1 = _mm512_fmadd_pd(x1, m, b);
                x2 = _mm512_fmadd_pd(x2, m, b); x3 = _mm512_fmadd_pd(x3, m, b);
                x4 = _mm512_fmadd_pd(x4, m, b); x5 = _mm512_fmadd_pd(x5, m, b);
                x6 = _mm512_fmadd_pd(x6, m, b); x7 = _mm512_fmadd_pd(x7, m, b);
                x8 = _mm512_fmadd_pd(x8, m, b); x9 = _mm512_fmadd_pd(x9, m, b);
                xa = _mm512_fmadd_pd(xa, m, b); xb = _mm512_fmadd_pd(xb, m, b);
                xc = _mm512_fmadd_pd(xc, m, b); xd = _mm512_fmadd_pd(xd, m, b);
                xe = _mm512_fmadd_pd(xe, m, b); xf = _mm512_fmadd_pd(xf, m, b);
            }
            __m512d s = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(x0, x1), _mm512_add_pd(x2, x3)),
                                      _mm512_add_pd(_mm512_add_pd(x4, x5), _mm512_add_pd(x6, x7)));
            s = _mm512_add_pd(s, _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(x8, x9), _mm512_add_pd(xa, xb)),
                                               _mm512_add_pd(_mm512_add_pd(xc, xd), _mm512_add_pd(xe, xf))));
            acc += _mm512_reduce_add_pd(s);
#pragma omp barrier
#pragma omp master
            t1 = now_s();
        }
        sink += acc;
        if (t1 - t0 < best) best = t1 - t0;
    }
    return (double)threads * FMA_ITERS * 16 * 8 * 2 / best / 1e9;
}
