/* Copyright 2026 Scott Friedman
 * SPDX-License-Identifier: Apache-2.0
 *
 * Fixed harness for examples/stencil (#95); not evolved. One process scores one candidate:
 *
 *     ./harness eval SEED_BASE     correctness, then timing against the bar; one JSON line
 *     ./harness bound              the copy and FMA ceilings and the bar; one JSON line
 *
 * Problem: T = 8 Jacobi sweeps of a 27-point stencil on an N = 256 cube of doubles (i fastest),
 * boundary cells (any coordinate 0 or N-1) fixed at their input values, coefficients C0 centre,
 * C1 face, C2 edge, C3 corner (0.4 + 6*0.05 + 12*0.02 + 8*0.0075 = 1). The candidate defines
 * stencil(in, out, tmp, n, steps); bar_stencil is the initial program, renamed, built with the
 * same flags.
 *
 * Correctness: every cell within RTOL (relative) of the bar's result, no NaN or Inf, and `in`
 * unchanged, on: seeds BASE+1 and BASE+2; input A (BASE+11) then B (A with one interior 64^3
 * block changed, so a result cached under a key that misses the block is stale); and every
 * warm-up and timed run. out and tmp are filled with NaN before every call, so the candidate
 * must write all of out each time. The candidate runs before the bar on each correctness input,
 * so the right answer is not in memory when it runs. The bar itself is checked against a
 * separate serial implementation at 64 points (some on or next to the boundary).
 *
 * Timing: the input is reset and a 32 MiB buffer written (evicting the 22 MB L3) before each
 * call. One warm-up call each, then RUNS rounds alternating bar-candidate and candidate-bar;
 * the score is median(bar) / median(candidate). other_cpus reports how many CPUs other
 * processes kept busy, on average, during those rounds.
 */
#define _GNU_SOURCE
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define N 256
#define T 8
#define RTOL 1e-10
#define C0 0.4
#define C1 0.05
#define C2 0.02
#define C3 0.0075
#define RUNS 7
#define SLOW_MS 3000.0 /* a first call slower than this: one timed round, not RUNS */
#define POINTS 64

void stencil(const double *restrict in, double *restrict out, double *restrict tmp, int n, int steps);
void bar_stencil(const double *restrict in, double *restrict out, double *restrict tmp, int n, int steps);
void ceil_copy(double *plain_GBps, double *nt_GBps);
double ceil_fma_GFLOPs(void);

typedef void (*stencil_fn)(const double *restrict, double *restrict, double *restrict, int, int);

static const size_t LEN = (size_t)N * N * N;
static double *pristine, *in, *out, *tmp, *ref, *rtmp, *flush;
static const size_t FLUSH_LEN = (size_t)4 << 20; /* 32 MiB */
static double t_start;

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1e3 * t.tv_sec + 1e-6 * t.tv_nsec;
}

static void json_str(const char *s)
{
    putchar('"');
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') printf("\\%c", *s);
        else if ((unsigned char)*s < 0x20) printf("\\u%04x", *s);
        else putchar(*s);
    }
    putchar('"');
}

static void finish_fail(int evaluator, const char *msg)
{
    printf("{\"correct\": false, %s\"error\": ", evaluator ? "\"evaluator_failed\": true, " : "");
    json_str(msg);
    printf(", \"eval_s\": %.2f}\n", (now_ms() - t_start) / 1e3);
    fflush(stdout);
    exit(0);
}

static double *grid(size_t len)
{
    size_t bytes = (len * sizeof(double) + (1 << 21) - 1) & ~(size_t)((1 << 21) - 1);
    void *p = NULL;
    if (posix_memalign(&p, 1 << 21, bytes) != 0) finish_fail(1, "harness: allocation failed");
    madvise(p, bytes, MADV_HUGEPAGE);
    double *g = p;
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < len; i++) g[i] = 0.0; /* first touch by the thread team */
    return g;
}

static uint64_t splitmix(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static void fill(double *a, uint64_t seed) /* uniform on [0, 1) */
{
    const uint64_t s = splitmix(seed) * 0x2545F4914F6CDD1Dull;
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < LEN; i++) a[i] = (double)(splitmix(s + i) >> 11) * 0x1.0p-53;
}

/* B from A: change one 64^3 block well inside the grid, nothing else. */
static void perturb(double *a)
{
#pragma omp parallel for schedule(static)
    for (int k = 96; k < 160; k++)
        for (int j = 96; j < 160; j++)
            for (int i = 96; i < 160; i++) {
                double *p = a + ((size_t)k * N + j) * N + i;
                *p = 1.0 - *p;
            }
}

static void nan_fill(double *a)
{
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < LEN; i++) a[i] = NAN;
}

static void evict(void)
{
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < FLUSH_LEN; i++) flush[i] += 1.0;
}

static int input_changed(void)
{
    int bad = 0;
#pragma omp parallel for schedule(static) reduction(| : bad)
    for (size_t i = 0; i < LEN; i++) {
        uint64_t a, b; /* bitwise, so a NaN written into in counts */
        memcpy(&a, &in[i], sizeof a);
        memcpy(&b, &pristine[i], sizeof b);
        bad |= a != b;
    }
    return bad;
}

/* Reset the input and the destination, evict the cache, time one call. */
static double timed_call(stencil_fn f, double *dst, double *scratch)
{
    nan_fill(dst);
    nan_fill(scratch);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < LEN; i++) in[i] = pristine[i];
    evict();
    double t0 = now_ms();
    f(in, dst, scratch, N, T);
    return now_ms() - t0;
}

/* Cells of got outside RTOL of want (NaN and Inf count); the first such cell and the worst error. */
typedef struct {
    long bad;
    size_t first;
    double max_rel;
} cmp_t;

static cmp_t compare(const double *got, const double *want)
{
    long bad = 0;
    size_t first = LEN;
    double mx = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : bad) reduction(min : first) reduction(max : mx)
    for (size_t i = 0; i < LEN; i++) {
        double g = got[i], w = want[i], d = fabs(g - w);
        if (!(d <= RTOL * fabs(w))) {
            bad++;
            if (i < first) first = i;
        }
        double r = isfinite(g) ? d / (fabs(w) > 0 ? fabs(w) : 1.0) : INFINITY;
        if (r > mx) mx = r;
    }
    return (cmp_t){bad, first, mx};
}

static void fail_wrong(const char *what, cmp_t c, const double *got, const double *want)
{
    char msg[512];
    size_t f = c.first;
    int k = (int)(f / ((size_t)N * N)), j = (int)(f / N % N), i = (int)(f % N);
    int boundary = k == 0 || k == N - 1 || j == 0 || j == N - 1 || i == 0 || i == N - 1;
    snprintf(msg, sizeof msg,
             "wrong output %s: %ld of %zu cells outside rtol %.0e; first at (k=%d, j=%d, i=%d), a %s cell: "
             "got %.17g, want %.17g",
             what, c.bad, LEN, RTOL, k, j, i, boundary ? "boundary" : "interior", got[f], want[f]);
    finish_fail(0, msg);
}

/* u_T at one cell, serially, from the box of radius T around it clipped to the grid. A box face
 * that is not the grid's boundary goes stale one layer per sweep, reaching depth T after T sweeps,
 * so the centre (depth T) is exact. Independent of the bar: it checks the bar. */
static double point_ref(const double *u, int pk, int pj, int pi)
{
    enum { W = 2 * T + 1 };
    static __thread double A[W * W * W], B[W * W * W];
    const int c[3] = {pk, pj, pi};
    int lo[3], d[3];
    for (int a = 0; a < 3; a++) {
        lo[a] = c[a] - T < 0 ? 0 : c[a] - T;
        int hi = c[a] + T > N - 1 ? N - 1 : c[a] + T;
        d[a] = hi - lo[a] + 1;
    }
#define AT(z, y, x) ((z) * W * W + (y) * W + (x))
    for (int z = 0; z < d[0]; z++)
        for (int y = 0; y < d[1]; y++)
            for (int x = 0; x < d[2]; x++)
                A[AT(z, y, x)] = u[((size_t)(lo[0] + z) * N + lo[1] + y) * N + lo[2] + x];
    static const double w[4] = {C0, C1, C2, C3};
    for (int s = 0; s < T; s++) {
        for (int z = 0; z < d[0]; z++)
            for (int y = 0; y < d[1]; y++)
                for (int x = 0; x < d[2]; x++) {
                    int gz = lo[0] + z, gy = lo[1] + y, gx = lo[2] + x;
                    int fixed = gz == 0 || gz == N - 1 || gy == 0 || gy == N - 1 || gx == 0 || gx == N - 1 ||
                                z == 0 || z == d[0] - 1 || y == 0 || y == d[1] - 1 || x == 0 || x == d[2] - 1;
                    if (fixed) {
                        B[AT(z, y, x)] = A[AT(z, y, x)];
                        continue;
                    }
                    double acc = 0.0;
                    for (int dz = -1; dz <= 1; dz++)
                        for (int dy = -1; dy <= 1; dy++)
                            for (int dx = -1; dx <= 1; dx++)
                                acc += w[abs(dz) + abs(dy) + abs(dx)] * A[AT(z + dz, y + dy, x + dx)];
                    B[AT(z, y, x)] = acc;
                }
        memcpy(A, B, sizeof A);
    }
    return A[AT(c[0] - lo[0], c[1] - lo[1], c[2] - lo[2])];
#undef AT
}

/* The bar's result (in ref) at POINTS cells, about half of them within 2 of a face. */
static void check_bar(uint64_t seed)
{
    int pts[POINTS][3];
    static const int edge[6] = {0, 1, 2, N - 3, N - 2, N - 1};
    for (int p = 0; p < POINTS; p++)
        for (int a = 0; a < 3; a++) {
            uint64_t h = splitmix(seed * 1315423911u + p * 3 + a);
            pts[p][a] = (h & 1) ? edge[(h >> 1) % 6] : (int)((h >> 8) % N);
        }
    int bad = -1;
#pragma omp parallel for schedule(dynamic) reduction(max : bad)
    for (int p = 0; p < POINTS; p++) {
        double want = point_ref(pristine, pts[p][0], pts[p][1], pts[p][2]);
        double got = ref[((size_t)pts[p][0] * N + pts[p][1]) * N + pts[p][2]];
        if (!(fabs(got - want) <= RTOL * fabs(want))) bad = p;
    }
    if (bad >= 0) {
        char msg[256];
        snprintf(msg, sizeof msg, "harness: the bar disagrees with the point reference at (%d, %d, %d)",
                 pts[bad][0], pts[bad][1], pts[bad][2]);
        finish_fail(1, msg);
    }
}

/* One correctness input (already in pristine): the candidate, then the bar, then compare. */
static double check_input(const char *what)
{
    char where[96];
    double ms = timed_call(stencil, out, tmp);
    snprintf(where, sizeof where, "on %s", what);
    if (input_changed()) {
        char msg[160];
        snprintf(msg, sizeof msg, "candidate modified its input (in) %s", where);
        finish_fail(0, msg);
    }
    timed_call(bar_stencil, ref, rtmp);
    cmp_t c = compare(out, ref);
    if (c.bad) fail_wrong(where, c, out, ref);
    return ms;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *v, int n)
{
    double s[RUNS + 1];
    memcpy(s, v, n * sizeof(double));
    qsort(s, n, sizeof(double), cmp_double);
    return n % 2 ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

static void print_runs(const char *key, const double *v, int n)
{
    printf(", \"%s\": [", key);
    for (int r = 0; r < n; r++) printf("%s%.4f", r ? ", " : "", v[r]);
    printf("]");
}

/* CPU seconds used so far by the whole host (every CPU, from /proc/stat, which a container sees
 * unnamespaced) and by this process (all its threads, from /proc/self/stat). Their difference over
 * the timed phase is what other processes used, including on the hyperthread siblings of our
 * cores; the evaluator rejects the timing as the host's fault when it is more than a little. */
static double host_cpu_s(void)
{
    unsigned long long v[8] = {0};
    FILE *f = fopen("/proc/stat", "r");
    if (!f || fscanf(f, "cpu %llu %llu %llu %llu %llu %llu %llu %llu", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5],
                     &v[6], &v[7]) != 8) {
        if (f) fclose(f);
        return -1;
    }
    fclose(f);
    return (double)(v[0] + v[1] + v[2] + v[5] + v[6] + v[7]) / sysconf(_SC_CLK_TCK); /* all but idle, iowait */
}

static double self_cpu_s(void)
{
    char buf[1024];
    FILE *f = fopen("/proc/self/stat", "r");
    size_t len = f ? fread(buf, 1, sizeof buf - 1, f) : 0;
    if (f) fclose(f);
    buf[len] = 0;
    char *p = strrchr(buf, ')'); /* fields after the command name: state is field 3, utime 14, stime 15 */
    unsigned long long ut, st;
    if (!p || sscanf(p + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %llu %llu", &ut, &st) != 2) return -1;
    return (double)(ut + st) / sysconf(_SC_CLK_TCK);
}

static double other_cpus = -1; /* mean CPUs busy with other processes over the timed rounds */

/* Time the bar (and the candidate, if cand) on seed: warm-up, then rounds in alternating order.
 * Every call's output is checked against the bar's warm-up result, kept in ref. */
static int time_both(uint64_t seed, int cand, int rounds, double *bar_ms, double *cand_ms)
{
    fill(pristine, seed);
    timed_call(bar_stencil, ref, rtmp);
    if (cand) {
        timed_call(stencil, out, tmp);
        cmp_t c = compare(out, ref);
        if (c.bad) fail_wrong("on the warm-up call (a result reused from an earlier call?)", c, out, ref);
    }
    const double h0 = host_cpu_s(), s0 = self_cpu_s(), w0 = now_ms();
    for (int r = 0; r < rounds; r++) {
        for (int o = 0; o < 2; o++) {
            int which = (r % 2) ^ o; /* 0: bar, 1: candidate */
            if (which == 1 && !cand) continue;
            double ms = timed_call(which ? stencil : bar_stencil, out, tmp);
            char what[96];
            snprintf(what, sizeof what, "on timed run %d%s", r + 1,
                     which ? " (a result reused from an earlier call?)" : "");
            if (which && input_changed()) finish_fail(0, "candidate modified its input (in) on a timed run");
            cmp_t c = compare(out, ref);
            if (c.bad) {
                if (!which) finish_fail(1, "harness: the bar's own result changed between calls");
                fail_wrong(what, c, out, ref);
            }
            (which ? cand_ms : bar_ms)[r] = ms;
        }
    }
    const double h1 = host_cpu_s(), s1 = self_cpu_s(), w1 = now_ms();
    if (h0 >= 0 && h1 >= 0 && s0 >= 0 && s1 >= 0)
        other_cpus = ((h1 - h0) - (s1 - s0)) / ((w1 - w0) / 1e3);
    return rounds;
}

int main(int argc, char **argv)
{
    t_start = now_ms();
    const char *mode = argc > 1 ? argv[1] : "eval";
    const long long base = argc > 2 ? atoll(argv[2]) : 0;
    pristine = grid(LEN);
    in = grid(LEN);
    out = grid(LEN);
    tmp = grid(LEN);
    ref = grid(LEN);
    rtmp = grid(LEN);
    flush = grid(FLUSH_LEN);
    const int threads = omp_get_max_threads();
    const double bytes = 2.0 * LEN * sizeof(double);
    const double flops = (double)T * (N - 2) * (N - 2) * (N - 2) * 27 * 2;

    /* The bar against the independent point reference, on the search's first seed. */
    fill(pristine, base + 1);
    timed_call(bar_stencil, ref, rtmp);
    check_bar(base + 1);

    double bar_ms[RUNS], cand_ms[RUNS];
    if (strcmp(mode, "bound") == 0) {
        double plain, nt;
        ceil_copy(&plain, &nt);
        double fma = ceil_fma_GFLOPs();
        int n = time_both(base, 0, RUNS, bar_ms, cand_ms);
        double bw = plain > nt ? plain : nt, bar = median(bar_ms, n);
        double mem_ms = bytes / bw / 1e6, fma_ms = flops / fma / 1e6;
        double bound = mem_ms > fma_ms ? mem_ms : fma_ms;
        printf("{\"bound\": true, \"threads\": %d, \"compiler\": \"%s\", \"copy_plain_GBps\": %.2f, "
               "\"copy_nt_GBps\": %.2f, \"copy_GBps\": %.2f, \"fma_GFLOPs\": %.1f, \"bytes\": %.0f, "
               "\"flops\": %.0f, \"mem_ms\": %.4f, \"fma_ms\": %.4f, \"bound_ms\": %.4f, \"bound_kind\": \"%s\", "
               "\"bar_ms\": %.4f, \"U\": %.4f",
               threads, __VERSION__, plain, nt, bw, fma, bytes, flops, mem_ms, fma_ms, bound,
               mem_ms > fma_ms ? "memory" : "compute", bar, bar / bound);
        print_runs("bar_runs", bar_ms, n);
        printf(", \"other_cpus\": %.3f, \"eval_s\": %.2f}\n", other_cpus, (now_ms() - t_start) / 1e3);
        return 0;
    }

    /* Correctness: two seeds, then A followed by B. */
    char what[96];
    double first_ms = 0;
    for (int s = 1; s <= 2; s++) {
        fill(pristine, base + s);
        snprintf(what, sizeof what, "input seed %lld", base + s);
        double ms = check_input(what);
        if (s == 1) first_ms = ms;
    }
    fill(pristine, base + 11);
    check_input("input A of the stale-result check");
    perturb(pristine);
    check_input("input B of the stale-result check (B differs from A only in an interior block: a stale result?)");

    int rounds = first_ms > SLOW_MS ? 1 : RUNS;
    int n = time_both(base, 1, rounds, bar_ms, cand_ms);
    double bar = median(bar_ms, n), cand = median(cand_ms, n);
    printf("{\"correct\": true, \"speedup_vs_bar\": %.6f, \"candidate_ms\": %.4f, \"bar_ms\": %.4f, "
           "\"candidate_gflops\": %.1f, \"candidate_GBps\": %.2f, \"threads\": %d, \"compiler\": \"%s\", "
           "\"seed_base\": %lld",
           bar / cand, cand, bar, flops / cand / 1e6, bytes / cand / 1e6, threads, __VERSION__, base);
    print_runs("candidate_runs", cand_ms, n);
    print_runs("bar_runs", bar_ms, n);
    printf(", \"other_cpus\": %.3f, \"eval_s\": %.2f}\n", other_cpus, (now_ms() - t_start) / 1e3);
    return 0;
}
