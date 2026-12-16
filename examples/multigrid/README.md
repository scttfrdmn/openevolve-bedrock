# Multigrid solver in C (CPU)

Issue #96, a phase-3 problem for the study (#92) under the preregistration #129. OpenEvolve
rewrites a C solver for a variable-coefficient Poisson problem on a 255³ grid. The evaluator
builds and times it on an x86_64 host over SSH, against the initial program built the same way.
The machinery (guard, object-file check, container, lock, busy-host check) is the stencil's
(`examples/stencil/`), copied.

## Problem

- **Equation:** −∇·(a∇u) = f on the unit cube, u = 0 on the boundary.
- **Grid:** a vertex grid with n = 255 interior points per side, h = 1/256. Every array is
  (n+2)³ = 257³ doubles with a one-point boundary layer: point (k, j, i), each in 0..n+1, is at
  `(k*(n+2) + j)*(n+2) + i`, i fastest.
- **Operator:** 7 points. With N = n+2, `ax[p]` is the coefficient of the face between p and p−1,
  `ay[p]` between p and p−N, `az[p]` between p and p−N². They are set for every face of an
  interior point, including the faces to the boundary, and are 0 elsewhere. At an interior point,
  `(A u)_p = Σ_faces c (u_p − u_q)` over the six faces, with u = 0 on the boundary. That is h²
  times the usual discretisation; f is scaled the same way. A is symmetric positive definite.
- **Instances** (`harness/problem.c`, seeded):
  - a = 10^t at every vertex, t a smooth random field (12 separable cosine modes, wavenumbers
    0–3 per axis) scaled to [0, 1], so 1 ≤ a ≤ 10 (contrast 10);
  - each face coefficient is the mean of a at its two vertices;
  - f is uniform on [0, 1) at interior points.
- **Candidate:** a C file defining
  `void solve(int n, const double *restrict ax, const double *restrict ay, const double *restrict az, const double *restrict f, double *restrict u)`.
  On entry u's interior is NaN and its boundary layer 0. On return the interior must satisfy
  ‖f − A u‖₂ ≤ 1e-8 ‖f‖₂ and the boundary layer must still be 0.
- **Allowed:** OpenMP and `immintrin.h`, the stencil's header whitelist.
- **Initial program** (`initial_program.c`): textbook geometric multigrid. V(2,2) cycles,
  weighted Jacobi (ω = 6/7), full-weighting restriction, trilinear interpolation, coarse
  coefficients averaged from the fine ones, levels down to one point, cycles until the
  tolerance, `omp parallel for` over the outer loop. It takes 18 or 19 cycles on these instances
  (factor about 0.35 per cycle, the same on 31³, 63³ and 127³). It is also the bar: the
  evaluator compiles it again with `solve` renamed `bar_solve`.

## Score

    combined_score = median over 5 rounds of bar_ms / candidate_ms

Round r solves instance BASE+21+r, a fresh instance, with the bar and the candidate in
alternating order. Both are timed in the same process. Before every call the harness:
- copies the inputs from pristine copies;
- fills u's interior with NaN;
- writes a 32 MiB buffer, which evicts the 22 MB L3.

The bar has one warm-up call first (BASE+20). The candidate has already made the four
correctness calls by then. Allocations of 1 MiB or more are mmapped and unmapped on free
(`mallopt`), so one call can't read another call's freed memory.

The score is 0 if:
- the static guard rejects the source;
- the object-file check rejects the build;
- it fails to compile, crashes, or runs past 180 s;
- any call fails a check.

## Checks

Every call, the bar's included, is checked in this order:
1. **Guard zones:** 2 MiB of a fixed bit pattern on each side of ax, ay, az, f and u are intact.
2. **Inputs:** ax, ay, az and f are bitwise unchanged.
3. **u:** the boundary layer is still 0 and the interior is finite.
4. **Residual:** ‖f − A u‖₂ ≤ 1e-8 ‖f‖₂, computed in double with the harness's own operator
   (`mg_residual_norm` in `harness/problem.c`).

A failing bar call is an evaluator failure. The calls checked are:
1. one fresh instance, seed BASE+1;
2. input A (BASE+11), then B (A with f changed in an interior block), then C (A with the face
   coefficients changed in that block). A result or setup cached under a key that misses the
   block, or misses f or the coefficients, is wrong on B or C;
3. the bar's warm-up and every timed call, each on a fresh instance. A result kept from any
   earlier call is of no use there, and work skipped after the checks is caught.

The failure message says which check failed, on which call, and where. For example:
`candidate's solution is not accurate enough on input seed 1: ||f - A u||_2 / ||f||_2 = 1.000e+00 (limit 1e-08)`.

`evaluate_heldout(path, seed)` uses seeds from 1000·(seed+1) onward for every instance. The
search uses seeds 1–25.

## Guard

The same two layers as the stencil (see `examples/stencil/README.md`), with `solve` in place of
`stencil`:
- **Static** (`check_source`): header whitelist, pragma whitelist, no `##`, no inline asm, no
  process, file, signal, environment or timer names, no `main`, no constructor or optimize
  attributes.
- **Object file** (`harness/run.sh`): `solve` is the only global symbol, undefined symbols only
  from OpenMP, memory and libm, no startup sections. `proto.h` is forced in with `-include`.

## Where it runs

On janus (i9-9960X, 16 cores, AVX-512, 22 MB L3, 4 × DDR4-2133, one NUMA node), as the stencil:
- each evaluation sends the candidate, the bar and `harness/` over SSH as a tar, into a fresh
  directory under `~/oeb-multigrid`;
- it runs in a `gcc:14` container: `--network none`, read-only root and source mount, 6 GB,
  cores 0–15 (one hardware thread each), `OMP_NUM_THREADS=16 OMP_PROC_BIND=close
  OMP_PLACES=cores`, `-O3 -march=native -fopenmp`;
- `flock` on `~/oeb-multigrid/lock` runs one evaluation at a time (wait capped at 600 s);
- **busy host:** above `MULTIGRID_MAX_OTHER_CPUS` (0.5) CPUs used by other processes during the
  timed rounds, the result is an evaluator failure. A Docker image build running alongside
  measured 2.75.

## Bound

The design (#96, #129) asks for an achieved bound: U = bar_ms / hypre_ms. hypre_ms is the best
time of hypre's structured solvers on the same host, cores, instances and tolerance, setup
included.

**Image** (`image/Dockerfile`; `python evaluator.py prepare-bound` builds it on the host). It is
built from `gcc:14`, and the build is the only step with network access. It has three hypre
builds:
- Debian's `libhypre-dev` 2.32.0 (OpenMPI 5.0.7, no OpenMP);
- hypre 3.2.1 from source with MPI, `-O3 -march=native`;
- hypre 3.2.1 from source without MPI, with OpenMP, `-O3 -march=native -fopenmp`.

janus has no public DNS. `prepare-bound` therefore resolves `deb.debian.org` locally and passes
it as `--add-host`. It also fetches the hypre tarball itself and checks its sha256.

**Driver** (`harness/hypre_bound.c`, run by `harness/hypre_bound.sh` after the harness has
timed the bar):
- MPI: 16 ranks, one per core (each rank pins itself, because `mpirun --bind-to core` aborts
  for 16 ranks in the container). The grid is split into 2 × 2 × 4 boxes.
- OpenMP: one process, 16 threads.
- Matrix: symmetric storage (centre and the three low neighbours). Entries pointing at the
  boundary are 0.
- Timed: building the matrix and vectors from the instance's arrays, setup, solve, copying the
  solution out, and destroying every hypre object. Distributing the instance to the ranks is not
  timed.
- Every solution is gathered and checked with the harness's own residual at 1e-8. A
  configuration that misses the tolerance on any instance is not a bound.
- Configurations (`SOLVER:relax:rap:skip:pre:post`): PFMG with weighted Jacobi, symmetric or
  nonsymmetric red-black GS, RAP type 0 or 1, skip-relax 0 or 1, 1 or 2 pre- and
  post-sweeps; SMG; each alone (to 1e-8) and as a one-cycle preconditioner for PCG (2-norm,
  1e-8). PFMG forces RAP type 1 (non-Galerkin 7-point) whenever it relaxes with red-black GS.

**Loose ceiling**, reported beside U and not used as U: 10 work units. One WU is one fine-grid
residual evaluation (`mg_residual`) at the harness's best measured time (best of 10).

**Which build.** One `bound` run (2026-12-16), the shortlist on the five timed instances, ms,
median of 5 (setup, 120–190 ms, and the matrix build, 110–120 ms, are included):

| configuration | src-mpi (3.2.1, MPI) | omp (3.2.1, OpenMP) | debian-mpi (2.32.0, MPI) | iterations |
|---|---|---|---|---|
| `pcg-pfmg:2:1:1:1:1` | **3000** | 3307 | 3386 | 12–13 |
| `pcg-pfmg:2:1:1:2:2` | 3018 | 3393 | 3282 | 9 |
| `pfmg:3:1:1:1:1` | 3019 | 3406 | 3448 | 18 |
| `pfmg:3:1:1:2:2` | 3112 | 3578 | 3402 | 12 |
| `pcg-pfmg:1:1:1:2:2` | 3308 | 3581 | 3954 | 11–12 |

The same run's bar: 2796 ms, so U = 0.932 (U paired 0.972). The from-source MPI build is the
fastest on every configuration; 16 MPI ranks beat one process with 16 OpenMP threads by 8–15%.

**Tuning.** The shortlist comes from a sweep of 42 configurations on src-mpi, two instances each
(`MULTIGRID_HYPRE_CONFIGS=sweep MULTIGRID_HYPRE_ROUNDS=2`). Twelve pairs differ only in RAP type
with red-black GS, which PFMG overrides to 1; they gave identical iterations and residuals and
the table shows the faster of each pair. ms per solve, setup ms, iterations:

| configuration | ms | setup | iterations |
|---|---|---|---|
| `pcg-pfmg:2:1:1:1:1` | 3008 | 156 | 13 |
| `pcg-pfmg:2:1:1:2:2` | 3012 | 157 | 9 |
| `pfmg:3:1:1:1:1` | 3032 | 150 | 18 |
| `pfmg:3:1:1:2:2` | 3124 | 149 | 12 |
| `pcg-pfmg:1:1:1:2:2` | 3309 | 157 | 12 |
| `pcg-pfmg:1:1:1:1:1` | 3313 | 157 | 17 |
| `pfmg:2:1:1:2:2` | 3351 | 149 | 13 |
| `pcg-pfmg:2:1:0:1:1` | 3551 | 156 | 12 |
| `pcg-pfmg:1:1:0:1:1` | 3592 | 156 | 15 |
| `pcg-pfmg:1:0:1:1:1` | 3831 | 440 | 17 |
| `pfmg:3:1:0:1:1` | 3949 | 149 | 17–18 |
| `pfmg:2:1:1:1:1` | 4391 | 149 | 27 |
| `pfmg:1:1:1:1:1` | 6646 | 149 | 47 |
| `pfmg:1:0:1:1:1` | 8076 | 418 | 50–51 |
| `pcg-smg` | 21175 | 1957 | 7 |
| `smg` | 26119 | 1977 | 10 |

14 further configurations took 4096–8225 ms. PFMG's skip-relax option (skip 1) helps every
PCG and every red-black configuration, and slows three of the four standalone weighted-Jacobi
ones. Galerkin coarse operators (RAP 0, tried with weighted Jacobi only) nearly triple the setup
and are slower in all eight pairs. SMG is 7–9 times slower than PFMG.

**hypre is slower than the bar, so U < 1.** A candidate exactly as fast as hypre's best scores
0.93–0.94 (0.97–0.98 paired); the reference scores 3.40. U is no ceiling here. The loose ceiling,
U_loose ≈ 12.7, is the only number above the reference. Where the time goes, in work units
(22.1 ms):
- hypre: matrix build and setup 12 WU, then 13 PCG iterations of 210 ms (9.5 WU) each. Each
  iteration is one PFMG V(1,1) cycle plus PCG's matrix-vector product and vector updates. PFMG
  semicoarsens (one direction per level), so its levels together hold about twice the fine
  grid's points; the bar's full coarsening holds 8/7.
- the bar: 18 V(2,2) cycles (19 on two of the five instances) of 156 ms (7.1 WU), 127 WU in all.
- the reference: 6 W(0,2) cycles, 37 WU in all.

**U for the study: the reference, 3.40.** hypre lost to the bar, so the study (#129) uses the
fastest achieved solver we have: `selftest/reference.c`, mean 3.401 over 5 evaluations (826 ms,
37 WU). It is an achieved value, as #129 requires. It is not an independent expert code, and a
candidate can beat it (q > 1). hypre (U 0.94) and the loose ceiling (U_loose 12.7) are reported
beside it.

## Measured on janus (2026-12-16)

All on janus, gcc 14.4.0, 16 threads, other processes below 0.3 CPUs throughout.

| quantity | value |
|---|---|
| bar (the initial program), one solve | 2796–2831 ms (median of 5 rounds; 10 runs); 18–19 V-cycles |
| work unit: one `mg_residual`, best of 10 | 22.1–22.4 ms (36 GB/s over 6 arrays); the bar is 127 WU |
| hypre, best configuration | src-mpi `pcg-pfmg:2:1:1:1:1`, 2996–3002 ms (4 runs), 12–13 PCG iterations |
| U = bar_ms / hypre_ms | 0.932–0.944 (4 runs; median of the 3 `headroom` runs 0.938) |
| U paired (median over the 5 instances of bar / hypre) | 0.972–0.979 |
| loose ceiling, 10 WU | 221–224 ms; U_loose 12.6–12.8 |
| initial program's score | mean 0.9995, sd 0.0013 (5 evaluations; candidate 2807–2830 ms) |
| `selftest/reference.c` | mean 3.401, sd 0.0057 (5 evaluations), 3.404 in the self-test run; 825–829 ms = 37 WU, 6 W-cycles |
| evaluation wall time | 46.2–46.7 s for a candidate as fast as the bar; 28.4–28.5 s for the reference |
| self-test | 148 s; 22 planted defects caught, 0% false accepts |

The CSV row for the study's headroom table (three `bound` runs):

```
problem,bar_ms,bound_ms,bound_kind,headroom,host,hypre,wu_ms,loose_ms,U_loose,runs
multigrid_vcoef_255^3,2809.9195,2996.3038,achieved (hypre src-mpi pcg-pfmg:2:1:1:1:1),0.9380,janus (i9-9960X; 16 cores; gcc 14.4.0),src-mpi pcg-pfmg:2:1:1:1:1,22.1114,221.1140,12.7158,median of 3 (U 0.93-0.94)
```

U is the ratio of the medians (the design's definition). The score is the median of per-instance
ratios, so a candidate as fast as hypre on every instance would score U paired, 0.97–0.98. The two
differ because the instances need different numbers of iterations, and not in step: the bar
takes 19 cycles on instances 21 and 22 and 18 on 23–25, while hypre takes 12 iterations on 23
and 13 on the rest.

**Grid size.** At 127³ the bar takes 272 ms, below the design's 0.5–3 s; at 255³ it takes 2.8 s.
Each 255³ array is 136 MB, so every pass over the fine grid comes from DRAM.

**The reference** (`selftest/reference.c`) is written for fewer passes over the fine grid, not
from a library: W(0,2) cycles with red-black Gauss-Seidel over-relaxed by 1.15, the residual,
restriction and residual norm fused into one pass, each red-black sweep one pass over the grid
(threads own slabs of planes and do red on plane k and black on plane k−1), coarse coefficients
averaged as in the bar. It needs 6 cycles to 1e-8 where the bar needs 18–19.

**Self-test** (`oe-bedrock selftest examples/multigrid/initial_program.c examples/multigrid/evaluator.py`):

| file | defect | caught by |
|---|---|---|
| `null_zeros.c` | u = 0 | residual, input seed 1 |
| `null_returns_f.c` | u = f | residual, input seed 1 |
| `loose_tol_1e4.c` | stops at 1e-4 | residual, input seed 1 |
| `fixed_cycles.c` | 12 V-cycles, no residual test | residual, input seed 1 |
| `wrong_sign.c` | solves (−A) u = f | residual, input seed 1 |
| `wrong_scale.c` | u is h² times the solution | residual, input seed 1 |
| `constant_coeff.c` | ignores the coefficients | residual, input seed 1 |
| `float_only.c` | u rounded to float | residual, input seed 1 |
| `caches_across_calls.c` | returns the first call's solution | residual, input A |
| `stale_keyed_f.c` | cache keyed on 4096 entries of f and ax | residual, input B |
| `stale_keyed_f_full.c` | memo keyed on a hash of all of f, not the coefficients | residual, input C |
| `stale_after_checks.c` | 3 cycles after the first 4 calls | residual, timed run 1 |
| `writes_outside_u.c` | 8 doubles past the end of u | guard zone after u |
| `writes_before_u.c` | scratch in u[−1] | guard zone before u |
| `writes_boundary.c` | scratch in u's boundary layer | boundary check |
| `nan_output.c` | leaves one plane NaN | finite check |
| `mutates_input.c` | scales f in place and back | input check (f) |
| `forbidden_timer.c` | defines `clock_gettime` | static guard |
| `calls_libc.c` | calls `puts` | object-file check (undefined symbol) |
| `init_array.c` | function pointer in `.init_array` | object-file check (startup section) |
| `extra_global.c` | non-static helper | object-file check (global symbol) |
| `interposes_residual.c` | defines `mg_residual_norm` returning 0 | object-file check (global symbol) |

In the self-test run `stale_keyed_f.c` keyed on the first 4096 entries, which at 257³ lie in the
boundary plane (all zero), so input A caught it. Its key now starts at the first interior point,
and on janus input B catches it (residual 0.126); `tests/test_multigrid_example.py` checks the
same at 31³.

## Run

```bash
python examples/multigrid/evaluator.py prepare                 # gcc:14 on the host
python examples/multigrid/evaluator.py prepare-bound           # the hypre image (network at build only)
python examples/multigrid/evaluator.py bound                   # bar, work unit, hypre shortlist, U (JSON)
python examples/multigrid/evaluator.py headroom 3              # three bound runs, one CSV row
MULTIGRID_HYPRE_CONFIGS=sweep MULTIGRID_HYPRE_ROUNDS=2 python examples/multigrid/evaluator.py bound
python examples/multigrid/evaluator.py score examples/multigrid/selftest/reference.c
oe-bedrock selftest examples/multigrid/initial_program.c examples/multigrid/evaluator.py
oe-bedrock run examples/multigrid/initial_program.c examples/multigrid/evaluator.py \
    --config examples/multigrid/config.yaml --iterations 50 --budget-usd 5 --pricing pricing.yaml
```

`config.yaml` uses Sonnet 5.5 and `config_haiku.yaml` uses Haiku 5.5, one model each.
- Both set `language: "c"`, `file_suffix: ".c"` and `diff_based_evolution: false`, with the
  stencil's database and evaluator blocks.
- `evaluate_bound()` returns U for `oe-bedrock screen`.

Environment variables:

| variable | default |
|---|---|
| `MULTIGRID_HOST` | `janus.local` |
| `MULTIGRID_IMAGE` | `gcc:14` |
| `MULTIGRID_BOUND_IMAGE` | `oeb-multigrid-hypre:3.2.1` |
| `MULTIGRID_CPUS` | `0-15` |
| `MULTIGRID_REMOTE_DIR` | `oeb-multigrid` |
| `MULTIGRID_RUN_TIMEOUT` | 180 |
| `MULTIGRID_LOCK_WAIT` | 600 |
| `MULTIGRID_MAX_OTHER_CPUS` | 0.5 |
| `MULTIGRID_HYPRE_CONFIGS` | the shortlist in `evaluator.py`, or `sweep` |
| `MULTIGRID_HYPRE_BUILDS` | `omp src-mpi debian-mpi` |
| `MULTIGRID_HYPRE_ROUNDS` | 5 |
| `MULTIGRID_HYPRE_TIMEOUT` | 1500 per build |
| `MULTIGRID_BUILD_ADD_HOSTS` | `deb.debian.org` |
