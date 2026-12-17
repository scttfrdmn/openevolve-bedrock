/* Copyright 2026 Scott Friedman
 * SPDX-License-Identifier: Apache-2.0
 *
 * Fixed harness for examples/multigrid (#96); not evolved. One process scores one candidate:
 *
 *     ./harness eval SEED_BASE     correctness, then timing against the bar; one JSON line
 *     ./harness bound SEED_BASE    the bar on the timed instances and the work unit; one JSON line
 *
 * Problem (problem.h): -div(a grad u) = f, zero Dirichlet boundary, NI^3 interior vertices, face
 * coefficients ax, ay, az and right-hand side f from a seeded instance. The candidate defines
 * solve(n, ax, ay, az, f, u); bar_solve is the initial program, renamed, built with the same flags.
 *
 * Correctness of a call: ||f - A u||_2 <= TOL ||f||_2 with the harness's own operator, in double;
 * u's interior finite; u's boundary layer still 0; ax, ay, az and f bitwise unchanged; and the
 * 2 MiB guard zones on both sides of every array the candidate sees still intact. u's interior is
 * filled with NaN before every call. Calls checked: seed BASE+1; input A (BASE+11),
 * then B (A with f changed in an interior block), then C (A with the coefficients changed in that
 * block), so a result or setup cached under a key that misses the block or one of the inputs is
 * stale; and every timed call. The bar's calls are checked the same way (a failure
 * there is the evaluator's).
 *
 * Timing: every timed call gets a fresh instance (BASE+21+r for round r), the same for the bar and
 * the candidate, so a result kept from any earlier call is of no use. Before each call the inputs
 * are copied from pristine copies and a 32 MiB buffer is written (evicting the 22 MB L3). One
 * warm-up call of the bar (BASE+20), then RUNS rounds alternating bar-candidate and candidate-bar; the
 * score is the median over rounds of bar_ms / candidate_ms. Allocations of 1 MiB or more are
 * mmapped and unmapped on free (mallopt), so freed memory from one call is not seen by the next.
 * other_cpus reports how many CPUs other processes kept busy, on average, during the rounds.
 */
#define _GNU_SOURCE
#ifdef __linux__
#include <malloc.h>
#endif
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "problem.h"

#define RUNS 5
#define SLOW_MS 10000.0 /* a first call slower than this: one timed round, not RUNS */
#define WU_TRIALS 10
#define GUARD ((size_t)1 << 18) /* doubles: 2 MiB on each side of every array the candidate sees */
#define GUARD_BITS 0x7FF4DEADBEEFF00Dull

void solve(int n, const double *restrict ax, const double *restrict ay, const double *restrict az,
           const double *restrict f, double *restrict u);
void bar_solve(int n, const double *restrict ax, const double *restrict ay, const double *restrict az,
               const double *restrict f, double *restrict u);
typedef void (*solve_fn)(int, const double *restrict, const double *restrict, const double *restrict,
                         const double *restrict, double *restrict);

static const size_t FLUSH_LEN = (size_t)4 << 20; /* 32 MiB */
static double *ax, *ay, *az, *f, *u;               /* what the solver sees, guarded */
static double *pax, *pay, *paz, *pf, *vtx, *rbuf, *flush;
static double t_start, fnorm;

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

static double *grid_raw(size_t len)
{
    size_t bytes = (len * sizeof(double) + (1 << 21) - 1) & ~(size_t)((1 << 21) - 1);
    void *p = NULL;
    if (posix_memalign(&p, 1 << 21, bytes) != 0) finish_fail(1, "harness: allocation failed");
#ifdef MADV_HUGEPAGE
    madvise(p, bytes, MADV_HUGEPAGE);
#endif
    double *g = p;
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < len; i++) g[i] = 0.0; /* first touch by the thread team */
    return g;
}

/* LEN doubles with GUARD doubles of a fixed bit pattern on each side. */
static double *guarded(void)
{
    double *g = grid_raw(LEN + 2 * GUARD);
    const uint64_t bits = GUARD_BITS;
    for (size_t i = 0; i < GUARD; i++) {
        memcpy(&g[i], &bits, sizeof bits);
        memcpy(&g[GUARD + LEN + i], &bits, sizeof bits);
    }
    return g + GUARD;
}

/* Offset (from the array's start, in doubles) of the first changed guard word, or 0 if intact. */
static long guard_broken(const double *a)
{
    for (size_t i = 0; i < GUARD; i++) {
        uint64_t lo, hi;
        memcpy(&lo, &a[-(long)GUARD + (long)i], sizeof lo);
        memcpy(&hi, &a[LEN + i], sizeof hi);
        if (lo != GUARD_BITS) return -(long)GUARD + (long)i;
        if (hi != GUARD_BITS) return (long)(LEN + i);
    }
    return 0;
}

static void evict(void)
{
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < FLUSH_LEN; i++) flush[i] += 1.0;
}

static void copy(double *dst, const double *src)
{
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < LEN; i++) dst[i] = src[i];
}

static size_t first_change(const double *a, const double *b) /* bitwise; LEN if none */
{
    size_t first = LEN;
#pragma omp parallel for schedule(static) reduction(min : first)
    for (size_t i = 0; i < LEN; i++) {
        uint64_t x, y;
        memcpy(&x, &a[i], sizeof x);
        memcpy(&y, &b[i], sizeof y);
        if (x != y && i < first) first = i;
    }
    return first;
}

static void at(size_t p, int *k, int *j, int *i)
{
    *k = (int)(p / ((size_t)NP * NP));
    *j = (int)(p / NP % NP);
    *i = (int)(p % NP);
}

/* Instance seed into the pristine copies; variant 1 changes f in a block, 2 the coefficients. */
static void load(uint64_t seed, int variant)
{
    mg_make_instance(seed, pax, pay, paz, pf, vtx);
    if (variant == 1) mg_perturb_f(pf);
    if (variant == 2) mg_perturb_coefficients(pax, pay, paz);
    fnorm = mg_norm_interior(pf);
}

/* Reset the inputs, NaN-fill u's interior (its boundary 0), evict the cache, time one call. */
static double timed_call(solve_fn fn)
{
    copy(ax, pax);
    copy(ay, pay);
    copy(az, paz);
    copy(f, pf);
#pragma omp parallel for schedule(static)
    for (int k = 0; k < NP; k++)
        for (int j = 0; j < NP; j++)
            for (int i = 0; i < NP; i++) {
                const int interior = k >= 1 && k <= NI && j >= 1 && j <= NI && i >= 1 && i <= NI;
                u[((size_t)k * NP + j) * NP + i] = interior ? NAN : 0.0;
            }
    evict();
    double t0 = now_ms();
    fn(NI, ax, ay, az, f, u);
    return now_ms() - t0;
}

static double max_rel = 0.0; /* the largest relative residual of any checked call */

/* Every check on the call just made; the first failure ends the evaluation. who: 0 the candidate
 * (its failure scores 0), 1 the bar (its failure is the evaluator's). */
static void check_call(int who, const char *what)
{
    char msg[640];
    const char *name = who ? "harness: the bar" : "candidate";
    static const char *const names[5] = {"ax", "ay", "az", "f", "u"};
    double *arrs[5] = {ax, ay, az, f, u};
    for (int a = 0; a < 5; a++) {
        long off = guard_broken(arrs[a]);
        if (off) {
            if (off < 0)
                snprintf(msg, sizeof msg, "%s wrote outside the arrays on %s: %s[%ld] changed, before the array's "
                         "start", name, what, names[a], off);
            else
                snprintf(msg, sizeof msg, "%s wrote outside the arrays on %s: %s[%ld] changed, past the array's "
                         "end (it has %zu doubles)", name, what, names[a], off, LEN);
            finish_fail(who, msg);
        }
    }
    const double *inp[4] = {ax, ay, az, f}, *pri[4] = {pax, pay, paz, pf};
    for (int a = 0; a < 4; a++) {
        size_t p = first_change(inp[a], pri[a]);
        if (p < LEN) {
            int k, j, i;
            at(p, &k, &j, &i);
            snprintf(msg, sizeof msg, "%s modified its input %s on %s: first at (k=%d, j=%d, i=%d), %.17g was %.17g",
                     name, names[a], what, k, j, i, inp[a][p], pri[a][p]);
            finish_fail(who, msg);
        }
    }
    size_t bad_b = LEN, bad_i = LEN;
#pragma omp parallel for schedule(static) reduction(min : bad_b, bad_i)
    for (int k = 0; k < NP; k++)
        for (int j = 0; j < NP; j++)
            for (int i = 0; i < NP; i++) {
                const size_t p = ((size_t)k * NP + j) * NP + i;
                const int interior = k >= 1 && k <= NI && j >= 1 && j <= NI && i >= 1 && i <= NI;
                if (interior ? !isfinite(u[p]) : u[p] != 0.0) {
                    if (interior && p < bad_i) bad_i = p;
                    if (!interior && p < bad_b) bad_b = p;
                }
            }
    if (bad_b < LEN || bad_i < LEN) {
        int k, j, i;
        size_t p = bad_b < LEN ? bad_b : bad_i;
        at(p, &k, &j, &i);
        snprintf(msg, sizeof msg,
                 bad_b < LEN ? "%s changed u's boundary layer on %s: u at (k=%d, j=%d, i=%d) is %.17g; it must stay 0"
                             : "%s left a non-finite value in u on %s: u at (k=%d, j=%d, i=%d) is %g (not written?)",
                 name, what, k, j, i, u[p]);
        finish_fail(who, msg);
    }
    const double rel = mg_residual_norm(ax, ay, az, f, u) / fnorm;
    if (!(rel <= TOL)) {
        snprintf(msg, sizeof msg, "%s's solution is not accurate enough on %s: ||f - A u||_2 / ||f||_2 = %.3e "
                 "(limit %.0e)", name, what, rel, TOL);
        finish_fail(who, msg);
    }
    if (!who && rel > max_rel) max_rel = rel;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(const double *v, int n)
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
    FILE *fp = fopen("/proc/stat", "r");
    if (!fp || fscanf(fp, "cpu %llu %llu %llu %llu %llu %llu %llu %llu", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5],
                      &v[6], &v[7]) != 8) {
        if (fp) fclose(fp);
        return -1;
    }
    fclose(fp);
    return (double)(v[0] + v[1] + v[2] + v[5] + v[6] + v[7]) / sysconf(_SC_CLK_TCK); /* all but idle, iowait */
}

static double self_cpu_s(void)
{
    char buf[1024];
    FILE *fp = fopen("/proc/self/stat", "r");
    size_t len = fp ? fread(buf, 1, sizeof buf - 1, fp) : 0;
    if (fp) fclose(fp);
    buf[len] = 0;
    char *p = strrchr(buf, ')'); /* fields after the command name: state is field 3, utime 14, stime 15 */
    unsigned long long ut, st;
    if (!p || sscanf(p + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %llu %llu", &ut, &st) != 2) return -1;
    return (double)(ut + st) / sysconf(_SC_CLK_TCK);
}

static double other_cpus = -1;

/* The bar's warm-up on BASE+20 (the candidate has had four calls already), then rounds r on fresh
 * instances BASE+21+r in alternating order, every call checked. other_cpus covers the whole loop;
 * instance generation in it runs on our own threads. */
static int time_both(long long base, int cand, int rounds, double *bar_ms, double *cand_ms)
{
    char what[96];
    load(base + 20, 0);
    timed_call(bar_solve);
    check_call(1, "the warm-up call");
    const double h0 = host_cpu_s(), s0 = self_cpu_s(), w0 = now_ms();
    for (int r = 0; r < rounds; r++) {
        load(base + 21 + r, 0);
        for (int o = 0; o < 2; o++) {
            int which = (r % 2) ^ o; /* 0: bar, 1: candidate */
            if (which == 1 && !cand) continue;
            double ms = timed_call(which ? solve : bar_solve);
            snprintf(what, sizeof what, "timed run %d (instance seed %lld)", r + 1, base + 21 + r);
            check_call(!which, what);
            (which ? cand_ms : bar_ms)[r] = ms;
        }
    }
    const double h1 = host_cpu_s(), s1 = self_cpu_s(), w1 = now_ms();
    if (h0 >= 0 && h1 >= 0 && s0 >= 0 && s1 >= 0) other_cpus = ((h1 - h0) - (s1 - s0)) / ((w1 - w0) / 1e3);
    return rounds;
}

int main(int argc, char **argv)
{
    t_start = now_ms();
#ifdef M_MMAP_THRESHOLD
    mallopt(M_MMAP_THRESHOLD, 1 << 20); /* fixed, so large blocks are always mmapped and unmapped on free */
#endif
    const char *mode = argc > 1 ? argv[1] : "eval";
    const long long base = argc > 2 ? atoll(argv[2]) : 0;
    ax = guarded();
    ay = guarded();
    az = guarded();
    f = guarded();
    u = guarded();
    pax = grid_raw(LEN);
    pay = grid_raw(LEN);
    paz = grid_raw(LEN);
    pf = grid_raw(LEN);
    vtx = grid_raw(LEN);
    flush = grid_raw(FLUSH_LEN);
    const int threads = omp_get_max_threads();
    double bar_ms[RUNS], cand_ms[RUNS], ratio[RUNS];

    if (strcmp(mode, "bound") == 0) {
        int n = time_both(base, 0, RUNS, bar_ms, cand_ms);
        /* The work unit: one fine-grid residual r = f - A u at the harness's best throughput, on
         * the last instance with the bar's solution in u. Best of WU_TRIALS, no eviction between. */
        rbuf = grid_raw(LEN);
        double wu = 1e30;
        for (int t = 0; t < WU_TRIALS; t++) {
            double t0 = now_ms();
            mg_residual(ax, ay, az, f, u, rbuf);
            double ms = now_ms() - t0;
            if (ms < wu) wu = ms;
        }
        const double bar = median(bar_ms, n), bytes = 6.0 * NI * NI * NI * sizeof(double);
        printf("{\"bound\": true, \"n\": %d, \"threads\": %d, \"compiler\": \"%s\", \"seed_base\": %lld, "
               "\"bar_ms\": %.4f, \"wu_ms\": %.4f, \"wu_GBps\": %.2f, \"bar_wu\": %.2f, \"loose_ms\": %.4f, "
               "\"U_loose\": %.4f",
               NI, threads, __VERSION__, base, bar, wu, bytes / wu / 1e6, bar / wu, 10 * wu, bar / (10 * wu));
        print_runs("bar_runs", bar_ms, n);
        printf(", \"other_cpus\": %.3f, \"eval_s\": %.2f}\n", other_cpus, (now_ms() - t_start) / 1e3);
        return 0;
    }

    char what[160];
    load(base + 1, 0);
    snprintf(what, sizeof what, "input seed %lld", base + 1);
    const double first_ms = timed_call(solve);
    check_call(0, what);
    load(base + 11, 0);
    timed_call(solve);
    snprintf(what, sizeof what, "input A of the stale-result check (seed %lld)", base + 11);
    check_call(0, what);
    load(base + 11, 1);
    timed_call(solve);
    check_call(0, "input B of the stale-result check (B is A with f changed in one interior block: a stale result?)");
    load(base + 11, 2);
    timed_call(solve);
    check_call(0, "input C of the stale-result check (C is A with the coefficients changed in one interior block: "
                  "a stale result or setup?)");

    int rounds = first_ms > SLOW_MS ? 1 : RUNS;
    int n = time_both(base, 1, rounds, bar_ms, cand_ms);
    for (int r = 0; r < n; r++) ratio[r] = bar_ms[r] / cand_ms[r];
    double bar = median(bar_ms, n), cand = median(cand_ms, n), score = median(ratio, n);
    printf("{\"correct\": true, \"speedup_vs_bar\": %.6f, \"candidate_ms\": %.4f, \"bar_ms\": %.4f, "
           "\"max_rel_residual\": %.3e, \"n\": %d, \"threads\": %d, \"compiler\": \"%s\", \"seed_base\": %lld",
           score, cand, bar, max_rel, NI, threads, __VERSION__, base);
    print_runs("candidate_runs", cand_ms, n);
    print_runs("bar_runs", bar_ms, n);
    printf(", \"other_cpus\": %.3f, \"eval_s\": %.2f}\n", other_cpus, (now_ms() - t_start) / 1e3);
    return 0;
}
