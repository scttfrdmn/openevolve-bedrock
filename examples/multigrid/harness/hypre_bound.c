/* Copyright 2026 Scott Friedman
 * SPDX-License-Identifier: Apache-2.0
 *
 * The achieved bound behind examples/multigrid's U (#96, #129): hypre's structured solvers on the
 * harness's instances, timed on the same host and cores, each solution checked with the harness's
 * own residual (problem.c) at the same tolerance. Built two ways by hypre_bound.sh:
 *
 *     -DUSE_MPI   one rank per core (mpirun -np 16), the grid split into 2 x 2 x 4 boxes
 *     (no MPI)    one process, hypre's OpenMP threads (a hypre built --without-MPI --with-openmp)
 *
 *     hypre_bound SEED_BASE LABEL [CONFIG ...]     one JSON line per configuration
 *
 * CONFIG is SOLVER:relax:rap:skip:pre:post, SOLVER one of pfmg, pcg-pfmg, smg, pcg-smg (relax and
 * rap are PFMG's codes; SMG uses only pre and post); "sweep" runs the list in sweep_configs().
 * Each configuration is timed once on each instance BASE+21 .. BASE+25 (the evaluator's timed
 * instances; the first HB_ROUNDS of them if that is set) after one untimed warm-up solve on
 * BASE+20. The time of a solve starts before the matrix and vectors are built from the instance's
 * arrays and ends after the solution has been copied out and every hypre object destroyed, so
 * setup is included. Distributing the instance to the ranks (MPI) and checking the solution
 * happen outside it.
 */
#define _GNU_SOURCE
#include <math.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "HYPRE_struct_ls.h"
#include "problem.h"
#ifdef USE_MPI
#include <mpi.h>
#define COMM MPI_COMM_WORLD
#else
#include <omp.h>
#define COMM 0
#endif

#define ROUNDS 5 /* the evaluator's timed instances; HB_ROUNDS may lower it for a screening sweep */
#define MAXCFG 128

typedef struct {
    char name[64];
    int solver; /* 0 PFMG, 1 SMG */
    int pcg;
    int relax, rap, skip, pre, post;
} cfg_t;

static int rank = 0, nranks = 1;
static int lo[3], hi[3], bx, by, bz; /* this rank's box, in 1..NI (x, y, z) */

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static void barrier(void)
{
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
}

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
    return (double)(v[0] + v[1] + v[2] + v[5] + v[6] + v[7]) / sysconf(_SC_CLK_TCK);
}

static double self_cpu_s(void)
{
    char buf[1024];
    FILE *fp = fopen("/proc/self/stat", "r");
    size_t len = fp ? fread(buf, 1, sizeof buf - 1, fp) : 0;
    if (fp) fclose(fp);
    buf[len] = 0;
    char *p = strrchr(buf, ')');
    unsigned long long ut, st;
    if (!p || sscanf(p + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %llu %llu", &ut, &st) != 2) return -1;
    return (double)(ut + st) / sysconf(_SC_CLK_TCK);
}

static double sum_all(double x)
{
#ifdef USE_MPI
    double y;
    MPI_Allreduce(&x, &y, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return y;
#else
    return x;
#endif
}

/* This rank's box: ranks laid out px x py x pz with x fastest; NI split as evenly as possible. */
static void decompose(void)
{
    int pdim[3] = {1, 1, 1};
    if (nranks == 16) {
        pdim[0] = 2, pdim[1] = 2, pdim[2] = 4;
    } else if (nranks == 8) {
        pdim[0] = 2, pdim[1] = 2, pdim[2] = 2;
    } else if (nranks == 4) {
        pdim[0] = 1, pdim[1] = 2, pdim[2] = 2;
    } else {
        pdim[2] = nranks;
    }
    int c[3] = {rank % pdim[0], rank / pdim[0] % pdim[1], rank / (pdim[0] * pdim[1])};
    for (int a = 0; a < 3; a++) {
        int q = NI / pdim[a], r = NI % pdim[a];
        lo[a] = 1 + c[a] * q + (c[a] < r ? c[a] : r);
        hi[a] = lo[a] + q + (c[a] < r ? 1 : 0) - 1;
    }
    bx = hi[0] - lo[0] + 1, by = hi[1] - lo[1] + 1, bz = hi[2] - lo[2] + 1;
}

/* Local copies of this rank's part: lax, lay, laz over the box extended by one on each high side
 * (so the faces to the high neighbours are there), lf over the box. */
static double *lax, *lay, *laz, *lf, *lu;
#define LE(k, j, i) ((((size_t)(k) - lo[2]) * (by + 1) + ((j) - lo[1])) * (bx + 1) + ((i) - lo[0]))
#define LB(k, j, i) ((((size_t)(k) - lo[2]) * by + ((j) - lo[1])) * bx + ((i) - lo[0]))
#define G(k, j, i) (((size_t)(k) * NP + (j)) * NP + (i))

static void pack(const int *l, const int *h, const double *ax, const double *ay, const double *az, const double *f,
                 double *ex, double *ey, double *ez, double *ff)
{
    const int ex_ = h[0] - l[0] + 2, ey_ = h[1] - l[1] + 2, fx = h[0] - l[0] + 1, fy = h[1] - l[1] + 1;
    for (int k = l[2]; k <= h[2] + 1; k++)
        for (int j = l[1]; j <= h[1] + 1; j++)
            for (int i = l[0]; i <= h[0] + 1; i++) {
                size_t q = ((size_t)(k - l[2]) * ey_ + (j - l[1])) * ex_ + (i - l[0]);
                ex[q] = ax[G(k, j, i)], ey[q] = ay[G(k, j, i)], ez[q] = az[G(k, j, i)];
                if (k <= h[2] && j <= h[1] && i <= h[0])
                    ff[((size_t)(k - l[2]) * fy + (j - l[1])) * fx + (i - l[0])] = f[G(k, j, i)];
            }
}

/* Rank 0 holds the whole instance; every rank gets its part. */
static void distribute(const double *ax, const double *ay, const double *az, const double *f)
{
    const size_t ne = (size_t)(bx + 1) * (by + 1) * (bz + 1), nb = (size_t)bx * by * bz;
#ifdef USE_MPI
    if (rank == 0) {
        for (int r = 1; r < nranks; r++) {
            int box[6];
            MPI_Recv(box, 6, MPI_INT, r, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            const size_t rne = (size_t)(box[3] - box[0] + 2) * (box[4] - box[1] + 2) * (box[5] - box[2] + 2);
            const size_t rnb = (size_t)(box[3] - box[0] + 1) * (box[4] - box[1] + 1) * (box[5] - box[2] + 1);
            double *buf = malloc((3 * rne + rnb) * sizeof(double));
            pack(box, box + 3, ax, ay, az, f, buf, buf + rne, buf + 2 * rne, buf + 3 * rne);
            MPI_Send(buf, (int)(3 * rne + rnb), MPI_DOUBLE, r, 2, MPI_COMM_WORLD);
            free(buf);
        }
        pack(lo, hi, ax, ay, az, f, lax, lay, laz, lf);
    } else {
        int box[6] = {lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]};
        MPI_Send(box, 6, MPI_INT, 0, 1, MPI_COMM_WORLD);
        double *buf = malloc((3 * ne + nb) * sizeof(double));
        MPI_Recv(buf, (int)(3 * ne + nb), MPI_DOUBLE, 0, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        memcpy(lax, buf, ne * sizeof(double));
        memcpy(lay, buf + ne, ne * sizeof(double));
        memcpy(laz, buf + 2 * ne, ne * sizeof(double));
        memcpy(lf, buf + 3 * ne, nb * sizeof(double));
        free(buf);
    }
#else
    (void)ne, (void)nb;
    pack(lo, hi, ax, ay, az, f, lax, lay, laz, lf);
#endif
}

/* Every rank's lu into rank 0's u (padded, boundary 0). */
static void collect(double *u)
{
#ifdef USE_MPI
    if (rank == 0) {
        for (int r = 0; r < nranks; r++) {
            int box[6] = {lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]};
            double *buf = lu;
            if (r > 0) {
                MPI_Recv(box, 6, MPI_INT, r, 3, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                size_t n = (size_t)(box[3] - box[0] + 1) * (box[4] - box[1] + 1) * (box[5] - box[2] + 1);
                buf = malloc(n * sizeof(double));
                MPI_Recv(buf, (int)n, MPI_DOUBLE, r, 4, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
            const int fx = box[3] - box[0] + 1, fy = box[4] - box[1] + 1;
            for (int k = box[2]; k <= box[5]; k++)
                for (int j = box[1]; j <= box[4]; j++)
                    for (int i = box[0]; i <= box[3]; i++)
                        u[G(k, j, i)] = buf[((size_t)(k - box[2]) * fy + (j - box[1])) * fx + (i - box[0])];
            if (r > 0) free(buf);
        }
    } else {
        int box[6] = {lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]};
        MPI_Send(box, 6, MPI_INT, 0, 3, MPI_COMM_WORLD);
        MPI_Send(lu, bx * by * bz, MPI_DOUBLE, 0, 4, MPI_COMM_WORLD);
    }
#else
    for (int k = lo[2]; k <= hi[2]; k++)
        for (int j = lo[1]; j <= hi[1]; j++)
            for (int i = lo[0]; i <= hi[0]; i++) u[G(k, j, i)] = lu[LB(k, j, i)];
#endif
}

typedef struct {
    double total, build, setup, solve;
    int iters;
    double hypre_rel;
} result_t;

/* One timed solve with configuration c from this rank's local arrays into lu. */
static result_t run_one(const cfg_t *c)
{
    result_t res = {0};
    HYPRE_StructGrid grid;
    HYPRE_StructStencil stencil;
    HYPRE_StructMatrix A;
    HYPRE_StructVector b, x;
    HYPRE_StructSolver solver, precond = NULL;
    barrier();
    const double t0 = now_s();

    HYPRE_StructGridCreate(COMM, 3, &grid);
    HYPRE_StructGridSetExtents(grid, lo, hi);
    HYPRE_StructGridAssemble(grid);
    int offs[4][3] = {{0, 0, 0}, {-1, 0, 0}, {0, -1, 0}, {0, 0, -1}};
    HYPRE_StructStencilCreate(3, 4, &stencil);
    for (int e = 0; e < 4; e++) HYPRE_StructStencilSetElement(stencil, e, offs[e]);
    HYPRE_StructMatrixCreate(COMM, grid, stencil, &A);
    HYPRE_StructMatrixSetSymmetric(A, 1);
    HYPRE_StructMatrixInitialize(A);
    const size_t nb = (size_t)bx * by * bz;
    double *vals = malloc(4 * nb * sizeof(double));
#ifndef USE_MPI
#pragma omp parallel for schedule(static)
#endif
    for (int k = lo[2]; k <= hi[2]; k++)
        for (int j = lo[1]; j <= hi[1]; j++)
            for (int i = lo[0]; i <= hi[0]; i++) {
                const size_t q = LB(k, j, i), e = LE(k, j, i);
                const size_t sy = bx + 1, sz = (size_t)(bx + 1) * (by + 1);
                vals[4 * q + 0] = lax[e] + lax[e + 1] + lay[e] + lay[e + sy] + laz[e] + laz[e + sz];
                vals[4 * q + 1] = i == 1 ? 0.0 : -lax[e];
                vals[4 * q + 2] = j == 1 ? 0.0 : -lay[e];
                vals[4 * q + 3] = k == 1 ? 0.0 : -laz[e];
            }
    int entries[4] = {0, 1, 2, 3};
    HYPRE_StructMatrixSetBoxValues(A, lo, hi, 4, entries, vals);
    HYPRE_StructMatrixAssemble(A);
    free(vals);
    HYPRE_StructVectorCreate(COMM, grid, &b);
    HYPRE_StructVectorInitialize(b);
    HYPRE_StructVectorSetBoxValues(b, lo, hi, lf);
    HYPRE_StructVectorAssemble(b);
    HYPRE_StructVectorCreate(COMM, grid, &x);
    HYPRE_StructVectorInitialize(x);
    HYPRE_StructVectorSetConstantValues(x, 0.0);
    HYPRE_StructVectorAssemble(x);
    const double t1 = now_s();

    /* The multigrid itself, standalone (to TOL) or as one V-cycle of preconditioning for PCG. */
    HYPRE_StructSolver *mg = c->pcg ? &precond : &solver;
    if (c->solver == 0) {
        HYPRE_StructPFMGCreate(COMM, mg);
        HYPRE_StructPFMGSetRelaxType(*mg, c->relax);
        HYPRE_StructPFMGSetRAPType(*mg, c->rap);
        HYPRE_StructPFMGSetSkipRelax(*mg, c->skip);
        HYPRE_StructPFMGSetNumPreRelax(*mg, c->pre);
        HYPRE_StructPFMGSetNumPostRelax(*mg, c->post);
        HYPRE_StructPFMGSetRelChange(*mg, 0);
        HYPRE_StructPFMGSetPrintLevel(*mg, 0);
        if (c->pcg) {
            HYPRE_StructPFMGSetMaxIter(*mg, 1);
            HYPRE_StructPFMGSetTol(*mg, 0.0);
            HYPRE_StructPFMGSetZeroGuess(*mg);
        } else {
            HYPRE_StructPFMGSetMaxIter(*mg, 200);
            HYPRE_StructPFMGSetTol(*mg, TOL);
            HYPRE_StructPFMGSetZeroGuess(*mg); /* x = 0: skips the first residual */
            HYPRE_StructPFMGSetLogging(*mg, 1);
        }
    } else {
        HYPRE_StructSMGCreate(COMM, mg);
        HYPRE_StructSMGSetMemoryUse(*mg, 0);
        HYPRE_StructSMGSetNumPreRelax(*mg, c->pre);
        HYPRE_StructSMGSetNumPostRelax(*mg, c->post);
        HYPRE_StructSMGSetRelChange(*mg, 0);
        HYPRE_StructSMGSetPrintLevel(*mg, 0);
        if (c->pcg) {
            HYPRE_StructSMGSetMaxIter(*mg, 1);
            HYPRE_StructSMGSetTol(*mg, 0.0);
            HYPRE_StructSMGSetZeroGuess(*mg);
        } else {
            HYPRE_StructSMGSetMaxIter(*mg, 200);
            HYPRE_StructSMGSetTol(*mg, TOL);
            HYPRE_StructSMGSetZeroGuess(*mg);
            HYPRE_StructSMGSetLogging(*mg, 1);
        }
    }
    if (c->pcg) {
        HYPRE_StructPCGCreate(COMM, &solver);
        HYPRE_StructPCGSetTol(solver, TOL);
        HYPRE_StructPCGSetTwoNorm(solver, 1);
        HYPRE_StructPCGSetRelChange(solver, 0);
        HYPRE_StructPCGSetMaxIter(solver, 200);
        HYPRE_StructPCGSetLogging(solver, 1);
        HYPRE_StructPCGSetPrintLevel(solver, 0);
        if (c->solver == 0)
            HYPRE_StructPCGSetPrecond(solver, HYPRE_StructPFMGSolve, HYPRE_StructPFMGSetup, precond);
        else
            HYPRE_StructPCGSetPrecond(solver, HYPRE_StructSMGSolve, HYPRE_StructSMGSetup, precond);
        HYPRE_StructPCGSetup(solver, A, b, x);
        res.setup = now_s();
        HYPRE_StructPCGSolve(solver, A, b, x);
        HYPRE_StructPCGGetNumIterations(solver, &res.iters);
        HYPRE_StructPCGGetFinalRelativeResidualNorm(solver, &res.hypre_rel);
    } else if (c->solver == 0) {
        HYPRE_StructPFMGSetup(solver, A, b, x);
        res.setup = now_s();
        HYPRE_StructPFMGSolve(solver, A, b, x);
        HYPRE_StructPFMGGetNumIterations(solver, &res.iters);
        HYPRE_StructPFMGGetFinalRelativeResidualNorm(solver, &res.hypre_rel);
    } else {
        HYPRE_StructSMGSetup(solver, A, b, x);
        res.setup = now_s();
        HYPRE_StructSMGSolve(solver, A, b, x);
        HYPRE_StructSMGGetNumIterations(solver, &res.iters);
        HYPRE_StructSMGGetFinalRelativeResidualNorm(solver, &res.hypre_rel);
    }
    const double t3 = now_s();
    HYPRE_StructVectorGetBoxValues(x, lo, hi, lu);
    if (c->pcg) HYPRE_StructPCGDestroy(solver);
    HYPRE_StructSolver m = c->pcg ? precond : solver;
    if (c->solver == 0) HYPRE_StructPFMGDestroy(m);
    else HYPRE_StructSMGDestroy(m);
    HYPRE_StructGridDestroy(grid);
    HYPRE_StructStencilDestroy(stencil);
    HYPRE_StructMatrixDestroy(A);
    HYPRE_StructVectorDestroy(b);
    HYPRE_StructVectorDestroy(x);
    barrier();
    const double t4 = now_s();
    res.total = 1e3 * (t4 - t0);
    res.build = 1e3 * (t1 - t0);
    res.solve = 1e3 * (t3 - res.setup);
    res.setup = 1e3 * (res.setup - t1);
    return res;
}

static int parse(const char *s, cfg_t *c)
{
    char sol[16];
    memset(c, 0, sizeof *c);
    if (sscanf(s, "%15[a-z-]:%d:%d:%d:%d:%d", sol, &c->relax, &c->rap, &c->skip, &c->pre, &c->post) != 6) return 0;
    c->pcg = strncmp(sol, "pcg-", 4) == 0;
    const char *base = c->pcg ? sol + 4 : sol;
    if (strcmp(base, "pfmg") == 0) c->solver = 0;
    else if (strcmp(base, "smg") == 0) c->solver = 1;
    else return 0;
    snprintf(c->name, sizeof c->name, "%s", s);
    return 1;
}

static int sweep_configs(cfg_t *out)
{
    int n = 0;
    char s[64];
    for (int pcg = 0; pcg < 2; pcg++) {
        for (int relax = 1; relax <= 3; relax++)
            for (int rap = 0; rap <= 1; rap++)
                for (int skip = 0; skip <= 1; skip++)
                    for (int nu = 1; nu <= 2; nu++) {
                        if (pcg && relax == 3) continue; /* nonsymmetric RB-GS: not a symmetric preconditioner */
                        if (relax >= 2 && rap == 0) continue; /* PFMG forces rap 1 with red-black GS */
                        snprintf(s, sizeof s, "%spfmg:%d:%d:%d:%d:%d", pcg ? "pcg-" : "", relax, rap, skip, nu, nu);
                        parse(s, &out[n++]);
                    }
        snprintf(s, sizeof s, "%ssmg:0:0:0:1:1", pcg ? "pcg-" : "");
        parse(s, &out[n++]);
    }
    return n;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
#ifdef USE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    /* One rank per core: rank r on the r-th CPU this process may use (mpirun's own binding fails
     * for 16 ranks inside the container, so it runs with --bind-to none). */
    cpu_set_t allowed, mine;
    if (sched_getaffinity(0, sizeof allowed, &allowed) == 0) {
        for (int c = 0, seen = 0; c < CPU_SETSIZE; c++)
            if (CPU_ISSET(c, &allowed) && seen++ == rank % CPU_COUNT(&allowed)) {
                CPU_ZERO(&mine);
                CPU_SET(c, &mine);
                sched_setaffinity(0, sizeof mine, &mine);
                break;
            }
    }
#endif
    HYPRE_Initialize();
    const long long base = argc > 1 ? atoll(argv[1]) : 0;
    const char *hr = getenv("HB_ROUNDS");
    const int rounds = hr && atoi(hr) >= 1 && atoi(hr) <= ROUNDS ? atoi(hr) : ROUNDS;
    const char *label = argc > 2 ? argv[2] : "hypre";
    static cfg_t cfgs[MAXCFG];
    int ncfg = 0;
    for (int a = 3; a < argc && ncfg < MAXCFG; a++) {
        if (strcmp(argv[a], "sweep") == 0) ncfg += sweep_configs(cfgs + ncfg);
        else if (parse(argv[a], &cfgs[ncfg])) ncfg++;
        else if (rank == 0) fprintf(stderr, "hypre_bound: bad configuration %s\n", argv[a]);
    }
    decompose();
    const size_t ne = (size_t)(bx + 1) * (by + 1) * (bz + 1), nb = (size_t)bx * by * bz;
    lax = malloc(ne * sizeof(double)), lay = malloc(ne * sizeof(double)), laz = malloc(ne * sizeof(double));
    lf = malloc(nb * sizeof(double)), lu = malloc(nb * sizeof(double));
    double *ax = NULL, *ay = NULL, *az = NULL, *f = NULL, *vtx = NULL, *u = NULL;
    if (rank == 0) {
        ax = calloc(LEN, sizeof(double)), ay = calloc(LEN, sizeof(double)), az = calloc(LEN, sizeof(double));
        f = calloc(LEN, sizeof(double)), vtx = calloc(LEN, sizeof(double)), u = calloc(LEN, sizeof(double));
    }
    int threads = 1;
#ifndef USE_MPI
    threads = omp_get_max_threads();
#endif
    static result_t res[MAXCFG][ROUNDS];
    static double rel[MAXCFG][ROUNDS];
    double h0 = 0, s0 = 0, w0 = 0;
    for (int r = -1; r < rounds; r++) { /* r = -1: the warm-up instance, untimed */
        if (rank == 0) mg_make_instance(base + 21 + r, ax, ay, az, f, vtx);
        distribute(ax, ay, az, f);
        if (r == -1) {
            if (ncfg) run_one(&cfgs[0]);
            barrier();
            h0 = host_cpu_s(), s0 = sum_all(self_cpu_s()), w0 = now_s();
            continue;
        }
        const double fn = rank == 0 ? mg_norm_interior(f) : 1.0;
        for (int c = 0; c < ncfg; c++) {
            res[c][r] = run_one(&cfgs[c]);
            collect(u);
            if (rank == 0) rel[c][r] = mg_residual_norm(ax, ay, az, f, u) / fn;
        }
    }
    const double h1 = host_cpu_s(), s1 = sum_all(self_cpu_s()), w1 = now_s();
    if (rank == 0) {
        const double other = (h1 - h0 - (s1 - s0)) / (w1 - w0);
        for (int c = 0; c < ncfg; c++) {
            double t[ROUNDS], mx = 0;
            int ok = 1;
            for (int r = 0; r < rounds; r++) {
                t[r] = res[c][r].total;
                ok &= rel[c][r] <= TOL;
                if (!(rel[c][r] <= mx)) mx = rel[c][r];
            }
            qsort(t, rounds, sizeof(double), cmp_double);
            printf("{\"hypre\": true, \"label\": \"%s\", \"config\": \"%s\", \"ranks\": %d, \"threads\": %d, "
                   "\"n\": %d, \"seed_base\": %lld, \"median_ms\": %.4f, \"ok\": %s, \"max_rel_residual\": %.3e",
                   label, cfgs[c].name, nranks, threads, NI, base,
                   rounds % 2 ? t[rounds / 2] : 0.5 * (t[rounds / 2 - 1] + t[rounds / 2]), ok ? "true" : "false", mx);
            const char *keys[4] = {"runs", "build_ms", "setup_ms", "solve_ms"};
            for (int q = 0; q < 4; q++) {
                printf(", \"%s\": [", keys[q]);
                for (int r = 0; r < rounds; r++) {
                    const result_t *x = &res[c][r];
                    printf("%s%.4f", r ? ", " : "", q == 0 ? x->total : q == 1 ? x->build : q == 2 ? x->setup : x->solve);
                }
                printf("]");
            }
            printf(", \"iters\": [");
            for (int r = 0; r < rounds; r++) printf("%s%d", r ? ", " : "", res[c][r].iters);
            printf("], \"other_cpus\": %.3f}\n", other);
        }
        fflush(stdout);
    }
    HYPRE_Finalize();
#ifdef USE_MPI
    MPI_Finalize();
#endif
    return 0;
}
