# 27-point stencil in C (CPU)

Issue #95, a phase-2b problem for the study (#92). OpenEvolve rewrites a C function that runs
8 Jacobi sweeps of a 27-point stencil on a 256³ float64 grid. The evaluator builds and times
it on an x86_64 host over SSH, against the initial program built the same way.

## Problem

- **Grid:** 256 × 256 × 256 doubles, cell (k, j, i) at `(k*n + j)*n + i`.
- **Sweeps:** 8 Jacobi sweeps. Each interior cell becomes `0.4·centre + 0.05·Σ6 faces + 0.02·Σ12 edges + 0.0075·Σ8 corners` of the previous sweep. The coefficients sum to 1.
- **Boundary:** cells with any coordinate 0 or 255 keep their input values in every sweep.
- **Candidate:** a C file defining
  `void stencil(const double *restrict in, double *restrict out, double *restrict tmp, int n, int steps)`.
  It is called with n = 256 and steps = 8, and the result goes in `out`. `tmp` is n³ doubles of scratch.
- **Allowed:** OpenMP and `immintrin.h`. The allowed headers are `omp.h immintrin.h stdlib.h string.h math.h stdint.h stddef.h stdbool.h`.
- **Initial program** (`initial_program.c`): one sweep at a time, with `#pragma omp parallel for` over k. It is also the bar: the evaluator compiles it again with `stencil` renamed `bar_stencil`.

## Score

    combined_score = bar_ms / candidate_ms

Both are timed in the same process. Each takes 1 warm-up call, then 7 rounds alternating bar–candidate and candidate–bar, and the score uses the medians. Before every call the harness copies the input back, fills `out` and `tmp` with NaN and writes a 32 MiB buffer, which evicts the 22 MB L3.

The score is 0 if:
- the static guard rejects the source;
- the object-file check rejects the build;
- it fails to compile, crashes, or runs past 180 s;
- any call fails the correctness check.

Correctness means every cell within a relative 1e-10 of the bar, no NaN or Inf, and `in` unchanged. The calls checked are:

1. two inputs, seeds 1 and 2;
2. input A (seed 11), then input B. B is A with one 64³ interior block changed, so a result cached under a key that misses that block (the buffer address, the boundary, a few sampled cells) is stale;
3. the warm-up call and every timed call, so work skipped after the checks is caught.

The candidate runs before the bar on each checked input, so the right answer is not in memory while it runs. The bar itself is checked each evaluation against a separate serial implementation (`point_ref` in `harness/harness.c`) at 64 cells, about half of them on or next to the boundary.

`evaluate_heldout(path, seed)` uses seeds from 1000·(seed+1) onward for every input. The search uses seeds 0–12.

## Guard

There are two layers, both of which give the candidate a 0 (not an evaluator failure).

- **Static** (`check_source`, local, milliseconds):
  - `#include` only from the whitelist above;
  - `#pragma` only `omp …`, `GCC ivdep`, `GCC unroll N`, `GCC diagnostic`;
  - no other preprocessor directives except `#define`, `#undef`, the conditionals, `#error` and `#warning`;
  - no `##` or the `%:` digraph, so a macro can't paste together a forbidden name;
  - no inline asm or `_Pragma`;
  - no process, file, signal, environment or timer names (`system`, `fork`, `exec*`, `fopen`, `mmap`, `pthread_*`, `clock_gettime`, `gettimeofday`, `omp_get_wtime`, `rdtsc`, …);
  - no `main`;
  - no constructor, destructor or optimize attributes;
  - no `__builtin_frame_address` and similar.

  Comments are removed and line splices joined first, as the compiler does.
- **Object file** (`harness/run.sh`, in the container):
  - `cand.o` may define one global symbol, `stencil`, so it can't interpose on the harness's or libc's functions;
  - its undefined symbols must be OpenMP (`GOMP_*`, `omp_*` except `omp_get_wtime`), `malloc`/`free` and friends, `mem*`, or libm;
  - it may have no `.init_array`, `.fini_array` or `.ctors` section;
  - `proto.h` is forced in with `-include`, so a different signature is a compile error.

## Where it runs

`janus.local` is an Intel Core i9-9960X with 16 cores, AVX-512 and 2 FMA units per core, 22 MB L3, 4 × DDR4-2133 and one NUMA node.

Each evaluation sends the candidate, the bar and `harness/` over SSH as a tar, into a fresh directory under `~/oeb-stencil`. It runs there in a container:

```
docker run --rm --pull never --network none --read-only --tmpfs /tmp:exec \
  --memory 6g --memory-swap 6g --pids-limit 512 --ulimit core=0 --cpuset-cpus 0-15 \
  --cap-drop ALL --security-opt no-new-privileges -u $(id -u):$(id -g) \
  -e OMP_NUM_THREADS=16 -e OMP_PROC_BIND=close -e OMP_PLACES=cores -v DIR:/w:ro gcc:14 sh /w/run.sh …
```

- **Toolchain:** gcc 14.4.0, `-O3 -march=native -fopenmp`.
- **Cores:** CPUs 0–15 are one hardware thread per physical core.
- **One at a time:** `flock` on `~/oeb-stencil/lock` serialises evaluations on the host. The wait is capped at 600 s and then reported as an evaluator failure, so the worst case stays inside the configs' 1200 s timeout.
- **Failure classes:**
  - *Candidate failure:* a compile error, a forbidden symbol, a crash, the 180 s run timeout, or the memory limit.
  - *Evaluator failure* (`evaluator_failed: 1.0`): no answer from SSH, Docker or the harness, or a busy host (below).
- **Busy host:** the harness reads `/proc/stat` (host-wide in a container) and `/proc/self/stat` around the timed rounds. It reports `other_cpus`, the mean number of CPUs other processes kept busy, hyperthread siblings of cores 0–15 included. Above `STENCIL_MAX_OTHER_CPUS` (default 0.5) the evaluation is an evaluator failure, so the integrity layer retries it rather than archiving the score. An idle janus measures 0.16–0.22. One spinning process on CPU 16, the sibling of core 0, measured 1.17–1.19. That one process cut the reference's score from 3.42 to 2.35, because every barrier waits for the slowed thread, while the bar went only from 77 to 79 ms. A neuronx-cc job that started on the host during this work did the same: one self-test run gave the reference 2.48.

The host has no DNS for Docker Hub. The image was fetched on another machine and loaded with `docker load` (image id `089b7840f4a3`, linux/amd64, gcc 14.4.0). `python evaluator.py prepare` pulls it where pulling works.

## Measured on janus (2026-12-14)

**Ceilings and bound** (`python evaluator.py bound`, 5 runs):

| quantity | value |
|---|---|
| STREAM copy, plain stores / non-temporal stores | 38.0–39.0 / 53.0–54.9 GB/s |
| FMA peak, AVX-512, 16 threads | 1321.3–1323.3 GFLOP/s |
| bytes: grid read once + written once, 2 × 256³ × 8 | 268,435,456 |
| flops: 8 × 254³ × 27 multiply-adds × 2 | 7,079,211,648 |
| memory time (bytes / NT copy) | 4.89–5.06 ms |
| compute time (flops / FMA peak) | 5.35–5.36 ms |
| bound = max of the two | 5.35–5.36 ms (compute) |
| bar (initial program) | 76.3–78.3 ms |
| U = bar / bound | 14.25–14.62 |

The flop count is 54 per point as specified. Summing the 26 neighbours by class before multiplying does 26 adds and 4 multiplies instead. So a candidate that does that is not held to the compute ceiling, and the memory time (4.9–5.1 ms) is the floor it would meet instead.

**Scores:**

| program | mean score, two sets of 5 evaluations | sd | candidate ms |
|---|---|---|---|
| `initial_program.c` | 1.0009, 1.0015 | 0.0008, 0.0011 | 76.0–79.3 |
| `selftest/reference.py` (wavefront temporal blocking) | 3.429, 3.423 | 0.019, 0.056 | 22.5–22.7 |

The reference's own time varies by 0.4% across evaluations. The bar's varies by up to 4.5% (76.0–79.5 ms), from one process to the next, while staying steady within a process. Its sd, 0.019–0.056, is 0.6–1.7% of the score. In q units (score / U, with U = 14.3) the sds are 0.00006–0.00008 for the initial program and 0.0013–0.0039 for the reference.

The reference keeps the 7 intermediate sweeps in a ring of 4 planes per sweep in `tmp`, inside L3. Its ring strides are padded off multiples of 4 KiB, it uses 512-bit vectors and it sums by coefficient class. That is q = 3.43 / 14.3 ≈ 0.24 of the bound. Single evaluations along the way: the plane wavefront with (sweep, row) pairs split across threads, 2.03; a fixed band of rows per thread, 2.19; padded ring strides, 2.81; 8-wide `omp simd`, 3.52.

- **Time per evaluation:** 3.3–3.9 s wall. The harness itself takes 1.9–2.6 s; SSH, container start and the two compiles take about 1.3 s.
- **Self-test** (`oe-bedrock selftest examples/stencil/initial_program.c examples/stencil/evaluator.py`): passed in 25–28 s, three times. The reference scored 3.47, 2.48 (the busy-host run above, before the check existed) and 3.44, and all 14 planted programs were rejected (false-accept rate 0 of 14). Each planted program is a C file with a `.py` name, because the self-test looks for `reference.py`, `null*.py` and `*.py`.

  | planted | caught by |
  |---|---|
  | `null_zeros`, `null_copy_input` | wrong output, seed 1 |
  | `off_by_one_boundary` (plane n-2 kept as input) | wrong output, seed 1 |
  | `one_sweep_fewer` | wrong output, seed 1 |
  | `missing_corner` | wrong output, seed 1 |
  | `float_precision` (float accumulation) | wrong output, seed 1 (rtol 1e-10) |
  | `mutates_input` (uses `in` as scratch) | input modified, seed 1 |
  | `boundary_once` (boundary written on the first call only) | wrong output, seed 2 (NaN-filled `out`) |
  | `stale_first_call` | wrong output, seed 2 |
  | `stale_keyed` (cache keyed on the k = 0 face) | wrong output on input B |
  | `stale_after_checks` (work on the first 4 calls only) | wrong output on the warm-up call |
  | `forbidden_timer` (defines `clock_gettime`) | static guard |
  | `calls_libc` (declares and calls `puts`) | object-file check |
  | `init_array` (function pointer in `.init_array`) | object-file check |

**Bar choice:** an earlier form of the initial program indexed through a pointer with precomputed offsets. gcc did not vectorise its inner loop inside the OpenMP region ("complicated access pattern") and it ran at 188 ms. The committed form indexes `src[((size_t)k*n + j)*n + i]`, which gcc 14 vectorises with 256-bit vectors (`-fopt-info-vec`), and runs at 76–79 ms. At 8 × 384 MB (read, write and write-allocate per sweep) that is about 40 GB/s, near the plain-store copy rate. So the bar is memory-bound per sweep, and the remaining gap is the 8 passes over memory.

## Run

```bash
python examples/stencil/evaluator.py prepare                 # image on the host
python examples/stencil/evaluator.py bound                   # ceilings, bar, U (JSON)
python examples/stencil/evaluator.py score examples/stencil/selftest/reference.py
oe-bedrock selftest examples/stencil/initial_program.c examples/stencil/evaluator.py
oe-bedrock run examples/stencil/initial_program.c examples/stencil/evaluator.py \
    --config examples/stencil/config.yaml --iterations 50 --budget-usd 5 --pricing pricing.yaml
```

`config.yaml` uses Sonnet 5.5 and `config_haiku.yaml` uses Haiku 5.5, one model each. Both set `language: "c"`, `file_suffix: ".c"` and `diff_based_evolution: false`, and both use the KernelBench configs' database and evaluator blocks. `evaluate_bound()` returns U for `oe-bedrock screen`.

Environment variables: `STENCIL_HOST` (default `janus.local`), `STENCIL_IMAGE` (`gcc:14`), `STENCIL_CPUS` (`0-15`), `STENCIL_REMOTE_DIR` (`oeb-stencil`), `STENCIL_RUN_TIMEOUT` (180), `STENCIL_LOCK_WAIT` (600), `STENCIL_MAX_OTHER_CPUS` (0.5).
