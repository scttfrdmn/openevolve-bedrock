# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `experiments/study/phase4_{symreg,covering,maxcut}_{screen.json,prereg.md}` (#153, #129): the batch-1 screens' frozen calls. P3 makes 5 TIE calls and 1 no-call (symbolic regression with Haiku: q_max 0.653, probe gain −0.454). The phase-4 arms specs now set the example's `*_HOST: janus.local`, where the screens were evaluated.
- `SYMREG_HOST`, `COVERING_HOST`, `MAXCUT_HOST` (#153): run that example's worker on another host over ssh. The worker and its inputs go over stdin, and the result comes back on stdout. The CPU-time limit applies on that host. A failed ssh counts as the evaluator's failure, not the candidate's. Unset, behaviour is unchanged. This lets a host with no route to Bedrock (janus) evaluate while the LLM loop runs elsewhere.
- `examples/maxcut/` (#153, study phase 4): a max-cut heuristic on random 3-regular ±1-weighted graphs (400 vertices, 3 graphs per seed). The score is the mean over 6 graphs of cut / best-known cut. Best-known cuts for all 30 training and held-out graphs are in `best_known.json`, from CP-SAT (120 s, hinted) and simulated annealing, via `make_best_known.py` (needs `ortools`, not a dependency). Each `solve` call gets 2.5 s of CPU time. The greedy initial program gives q 0.710, and a 1 s annealer gives 0.953. The self-test has 1 null and 10 planted defects, with 0% false accepts. Compare spec: `experiments/study/phase4_maxcut_arms.yaml`.
- `examples/covering/` (#153, study phase 4): the (18, 7, 4) covering design. The score is 126 / (number of blocks), where 126 is the best-known size from the La Jolla Covering Repository (CC-BY-4.0); an invalid covering scores 0. The check is exact over all 3060 four-subsets, and each candidate gets 20 s of CPU time in its own process. The greedy initial program gives 174 blocks (q 0.724). The self-test has 1 null and 11 planted defects, with 0% false accepts. Compare spec: `experiments/study/phase4_covering_arms.yaml`.
- `examples/symreg/`: symbolic regression on a hidden formula (#153, study phase 4).
  - **Problem:** `problem.py` generates the formula from a seed and takes the first seed that passes frozen filters (seed 15).
  - **Score:** max(0, 1 − NMSE) on unseen points from [0.5, 4]³, a wider box than the 64 shown points from [1, 3]³. The generating formula scores 1.0, so U = 1 is achieved.
  - **Initial program:** a quadratic least-squares fit, q 0.38.
  - **Isolation and self-test:** CPU-limited worker, the kissing example's guard, 13 planted defects with 0% false accepts.
  - **Files:** `make_files.py` writes the configs, the initial program and the reference. `experiments/study/phase4_symreg_arms.yaml` is the compare spec.

## [0.5.0] - 2026-12-20

### Added
- `docs/field-guide.md` §7: phase 3 and the follow-up experiments.
  - Recall: disguised kissing turned a TIE into a WIN.
  - Mechanism: about 2/3 of the loop's lead came from revising parents.
  - Baselines: classical tuners, and mixed models at equal dollars.
  - Seeds needed per pair.
  - Budget: the loop's lead grows from 50 to 300 calls where best-of-N plateaus.
  - H200 re-measure: 9 of 15 WINs held; all 15 kept a positive A_c.
  - Re-measuring: on the GPU a pair was found on, all 15 WINs and 8 TIEs reproduce. Across GPUs, 12 of 21 WINs keep WIN.
  - Refs #129, #108, #137, #138, #136, #134, #147, #149.
- `experiments/study/h200/`: the #147 re-measure kit (`run.sh`, `noise_kb.py`, `analyze.py`; the tally is split by the phase-2a host), and the #134 re-run specs.
- `experiments/study/phase3_multigrid_{screen.json,prereg.md,arms.yaml}` (#96, #129): the re-screen's frozen calls (Sonnet TIE at q_max 1.099; Haiku no call at 0.769) and the Haiku compare spec.
- `examples/kernelbench/evaluator.py`: `KB_GPUS` sets docker's `--gpus` value (default `all`). `device=N` pins the container to one GPU of a shared host, for a cross-hardware re-measure on one GPU of a shared H200 box.
- `examples/kernelbench/config_mix.yaml` and `experiments/study/mixed_l2_47_arms.yaml` (#138): a Haiku 0.8 / Sonnet 0.2 ensemble arm against dollar-matched best-of-N for each model on L2-47.
- `experiments/study/seed_distribution.py` (#136): per-arm held-out q distribution (sd, 1 vs 2 Gaussian components by BIC, gap between modes) and, for each n from 3 up, the median A_c interval half-width and the fraction of n-seed draws with a decisive preregistered outcome. `n_needed` is the smallest n at which at least 80% of draws are decisive. Spec: `seeds_stencil_haiku_arms.yaml`, stencil with Haiku, seeds 5–19.
- No-LLM arms for the phase-3 problems (#137), for `kind: external` in `compare`.
  - `examples/multigrid/space.py`: the bar's textbook knobs, namely smoother (weighted Jacobi ω, red-black Gauss–Seidel, SOR ω), pre- and post-sweeps 0–3, V or W cycle, and coarsest grid.
  - `examples/kissing/space.py`: an iterated greedy on one shell of integer vectors with entries ±1/±2, parameterised by shell norm, pool size, removal count and acceptance temperature, with no known construction embedded. In trial runs it gave 332 at norm 4, 220 at norm 2 and 206 at norm 6.
  - Specs: `experiments/study/classical_{kissing,multigrid}_arms.yaml`, 50 evaluations and seeds 0–4, the same as the LLM arms' calls.
- `experiments/study/phase3_kissing_disguised_{screen.json,prereg.md,arms.yaml}` (#135, #129): the frozen screen-2 calls and the 5-seed compare spec.
- `examples/kissing/`: the disguised problem (#135). `KISSING_TRANSFORM=<seed>` checks the same condition with Q(v) = |Tv|² for a fixed random unimodular T (`transform.py`, det ±1, entries ≤ 3). The problem is still exactly 11-D kissing, and 593 is still achieved, but published constructions don't apply as written. `make_disguised.py` writes `config_disguised{,_haiku}.yaml` and `initial_program_disguised.py`. The prompt gives the Gram matrix and names neither the problem nor 593. The initial set is ±e₁. The first version used ±T⁻¹eᵢ, which hands over a Q-orthonormal frame: every Sonnet screen sample above q 0.9 built the plain construction on it.
- `experiments/study/phase3_kissing_{screen.json,prereg.md,arms.yaml}` (#97, #129): the plain kissing screen, its frozen calls under P3 (Sonnet TIE, q_max 0.981; Haiku no call, 0.739) and the 5-seed compare spec.
- `oe-bedrock remeasure --budget 50,100,...`: re-measures each run's best within each LLM-call budget, so one long run gives the winner at every shorter budget (#134). For evolution this is the checkpoint best at the largest checkpoint ≤ b; for best-of-N, the best sample with index ≤ b. Arms are reported as `<arm>@<b>`, compared only at the same budget. A program that wins at several budgets is scored once. The output goes to `remeasure_budgets.json`.
- Training-score manipulations for the L2-12 mechanism test (#108), off by default. `OE_BEDROCK_SCORE_THRESHOLD=t` shows a score below t as 0; `OE_BEDROCK_SCORE_NOISE=σ` adds Gaussian noise, seeded per program. Either one hides the evaluator's other metrics from the search, since they reveal the score. Held-out scoring is untouched. The ledger keeps the true score as `score_true`, and `oe-bedrock remeasure --winner true` picks each run's winner by it, as best-of-N's winner is picked.
- `examples/multigrid/`: evolve a C solver for −∇·(a∇u) = f on a 255³ vertex grid, zero Dirichlet boundary, 7-point operator, smooth random coefficients with contrast 10 (#96, a phase-3 problem under #129).
  - **Score:** median over 5 fresh instances of bar_ms / candidate_ms. The bar is the initial program, textbook V(2,2) cycles with weighted Jacobi, built with the same flags and timed in the same process: 2.80–2.83 s per solve on janus.
  - **Where it runs:** as the stencil, in a `gcc:14` container on janus over SSH, with the same guard, symbol check, busy-host check and isolation.
  - **Checks:** the harness's own residual, ‖f − Au‖₂ ≤ 1e-8 ‖f‖₂ in double, on every call; inputs unchanged; u's boundary still 0 and its interior NaN-filled before each call; 2 MiB guard zones around every array; a stale-result triple (f changed in a block, then the coefficients); every timed call on a fresh instance.
  - **Bound (achieved):** hypre's PFMG and SMG, alone and as PCG preconditioners, three builds (Debian's 2.32 with MPI; 3.2.1 from source with MPI and with OpenMP) in an image built from `gcc:14`, on the same host, cores, instances and tolerance, setup included. The fastest is hypre 3.2.1 from source with MPI on 16 ranks, PCG preconditioned by one PFMG V(1,1) cycle with symmetric red-black Gauss-Seidel: 3.00 s, 13 iterations. U = 0.93–0.94 (4 runs): hypre is slower than the bar on this problem. The loose ceiling, 10 fine-grid residual evaluations (221 ms), gives 12.6–12.8; it is reported beside U, not used as U. The study uses the hand-written reference, 3.40, as U (#129).
  - **Self-test:** 22 planted defects, 0% false accepts. The reference (`selftest/reference.c`: W(0,2) cycles, over-relaxed red-black Gauss-Seidel, residual and restriction in one pass) scores 3.40, sd 0.006; the initial program 1.000, sd 0.0013 (5 evaluations each). One evaluation takes 46 s for a candidate as fast as the bar.
- `examples/kissing/`: evolve an 11-D kissing configuration (#97). The program returns integer vectors with 0 ∉ C and min |x − y|² ≥ max |x|², checked exactly.
  - **Score:** |C| / 593, the best-known value, so the bound is achieved (#129).
  - **Limits:** 20 s of CPU time per seed, enforced by an exit the candidate can't catch. Stdlib-only static guard.
  - **Self-test:** 12 planted defects, 0% false accepts. The initial program scores 22/593 (q 0.037).
- `experiments/study/rule_phase3.yaml`: the phase-3 rule. It is revision 2 plus the screen's probe on the WIN side, with achieved bounds and 5 seeds per arm (#129).
- KernelBench: two own problems, outside the KernelBench suite, copied into the cache by `prepare.py` (`problems/custom_*.py`).
  - **`custom_1_MXFP4_Decode_GEMV`** (#93): bf16 activations [8, 4096] times an MXFP4 weight [14336, 4096] (packed E2M1, E8M0 scale per 32). U = 8.2 on an RTX 5090.
  - **`custom_2_SlidingWindow_GQA_Decode`** (#94): GQA decode with a 2048-token window, 32 query and 8 KV heads. U = 2.95.
  - **Configs:** each has its own (`config_mx_*`, `config_bf16_*`), because the generic prompt says float32.
  - **Self-tests:** planted defects and a hand-written reference.
- `roofline.py`: a problem may define `bound_bytes()` and `bound_flops()`; when it does, they replace the measured traffic and FlopCounterMode (which asserts on GQA SDPA).
- The evaluator self-test (`selftest.py`): planted files take the initial program's suffix, so C defects are `*.c`.
- `docs/field-guide.md` §7: phase 2b. On four problems outside KernelBench there were no WINs (4 TIE, 4 INCONCLUSIVE). Best-of-N ≤ 0.7 of the bound no longer predicts a win on its own (#92).
- `experiments/study/`: phase-2b screens, preregistered calls, arm specs and the general scorer `analyze_phase2b.py` (#101).
- `examples/stencil/`: evolve a C function for 8 Jacobi sweeps of a 27-point stencil on a 256³ float64 grid (#95).
  - **Score:** bar_ms / candidate_ms. The bar is the initial program, one sweep at a time under `omp parallel for`, built with the same flags and timed in the same process.
  - **Where it runs:** in a `gcc:14` container on an x86_64 host over SSH, with no network, read-only mounts, cores 0–15 and one evaluation at a time.
  - **Checks:** two seeds, a stale-result pair, NaN-filled outputs, the input checked unchanged, and every timed call checked, at rtol 1e-10. A static guard and an object-file symbol check sit in front.
  - **Busy host:** CPU time used by other processes during timing is measured; above 0.5 CPUs on average the result is an evaluator failure, not a score. One spinning sibling hyperthread cut the reference from 3.42 to 2.35.
  - **Bound on janus (i9-9960X):** 5.35 ms (FMA ceiling; the copy ceiling gives 4.9–5.1 ms). The bar is 76–78 ms, so U = 14.25–14.62.
  - **Self-test:** 14 planted defects, 0% false accepts.
  - **Reference:** a hand-written wavefront temporal-blocking candidate scores 3.42–3.43 (sd 0.019–0.056); the initial program's sd is 0.0008–0.0011.
- `examples/qsched/`: evolve a list-scheduling heuristic against CP-SAT's proved optima and bounds, on qsched's case-2 instances (#109).
  - **Instances:** 15 search and 15 held out, 836–9000 ops.
  - **Score:** reference / makespan, ≤ 1, with every schedule checked by qsched's oracle.
  - **Isolation:** the candidate runs in a separate process under a per-instance time limit, behind a stdlib-only static guard.
  - **Self-test:** planted defects, 0% false accepts.
  - **Initial program:** greedy in the given order, 0.83 (trn2gemm 0.91).
- `docs/field-guide.md` §7: the multi-problem study's result. The loop wins where best-of-N plateaus well below the bound, and ties where it reaches it. A single headroom number predicts this as well as the full screen (#92).
- `experiments/study/`: the phase-2a extra-seeds driver, the validity audit and the preregistered analysis. Also `rule_revision2.yaml`, the headroom-only rule frozen for phase 2b (#101).
- The no-LLM arm (#104). `oe-bedrock tune` searches a declared space (a module with `SPACE` and `render(config, source)`) with `openevolve_bedrock.tuner`, scoring each rendered program with the evaluator. It logs outcome lines and writes `best/` and a checkpoint. `compare` takes `{kind: external, command: [...]}`, with `{initial}`, `{evaluator}`, `{out}`, `{iterations}`, `{seed}` and `{config}` placeholders, so a tuner, a solver or simulated annealing sits in the same table at an equal evaluation budget. `openevolve_bedrock.standin.space` is the stand-in's declared space.
- `oe-bedrock screen screen.yaml`: the study's pre-run predictors per model (#106, #92).
  - **Headroom:** q of the bar and of the initial program against a bound U.
  - **Plateau:** the exact expected-record curve, q_max, the top-5 spread and the gain per doubling of samples.
  - **Hit rate h:** with a Wilson interval.
  - **Stepping stones:** children of 3 correct parents, with no population.
  - **Noise:** σ from re-evaluation, and σ/δ.
  - **Output:** a regime call per model (TIE-headroom / TIE-noise / TIE-oneshot / WIN-compounding / WIN-rescue / INCONCLUSIVE) from rules whose defaults reproduce the measured calibration cases. `prereg.md` carries the calls and the sha256 of screen.json and of the rules.

### Fixed
- KernelBench evaluator: a candidate that outlived `KB_TIMEOUT` kept its container, and the GPU, busy:
  `timeout` kills only the docker client. Containers are now named and force-removed after every run.
  On ceres one such container ran for 28 h under later timings (#134, #147).
- `examples/multigrid/config*.yaml`: `max_tokens` 32000 → 128000, and `timeout` 900 → 1800 s. In the first screen, Sonnet 5.5 hit the limit on 27 of 30 best-of-N samples and Haiku 5.5 on 16 of 60. Adaptive thinking took the whole budget before any answer text, and the 3 Sonnet samples that finished used about 29k tokens. At 64000, Sonnet best-of-N still hit the limit on 10 of 30 samples (median 56k output tokens), while evolution children hit it on 0 of 15. Effort stays at the model default, as in phases 1–2b (#96, #129).
- `examples/kissing/evaluator.py`: a worker past its wall-clock backstop is now an evaluator failure, retried under `OE_BEDROCK_FITNESS_INTEGRITY`, not a zero for that seed. Host load caused one such zero in the disguised screen. The guard now rejects `time.sleep`, which the CPU limit can't see; no candidate so far has used it.

## [0.4.0] - 2026-12-06

### Added
- `examples/nki/`: evolve an NKI kernel on a shared trn2, through an S3 queue to a box-side runner, since there is no SSH (#34).
  - **Runner** (`oe_runner.py`): `setup`, `probe`, `smoke`, `serve`, `pack`. It enforces the box's flock chip and core locks, CPU pinning, `chip.want_x` yielding, a per-candidate cap and the hard stop.
  - **Guard** (`guard.py`): an AST allow-list run on the Mac and again on the host before exec. The worker gets no AWS environment.
  - **Timing:** candidate vs `torch.compile(backend="neuron")` vs a copy-kernel floor, on one NeuronCore.
  - **First problem:** RMSNorm float32 [8192, 4096]. The initial kernel was already at 0.91 of the copy floor (2.9× the compiler), and evolution and best-of-N tied at about 3.0×.
  - AWS's `nrtpy` wheel is fetched at tarball build time with a pinned sha256 and never committed: its license is non-transferable (#100).
- `compare`: `budgets: [5, 10, 50]` reports each run's best within that many LLM calls, read from the ledger's write order (evolution) or sample indices (best-of-N). With `hit:`, it also reports the share of runs that reached the hit score at each budget. An arm `{kind: bestofn, match: {arm: X, by: usd}}` draws samples until it has spent arm X's LLM dollars at the same seed (`oe-bedrock bestofn --budget-usd --pricing`). Outcome ledger lines now carry the score (#103).
- `oe-bedrock remeasure COMPARE_DIR`: every arm's winner and the initial program re-scored fresh in one randomised, interleaved batch, through `evaluate_heldout` (or `evaluate` as a fresh re-timing). It reports per program, per arm (mean and sd over runs), and per pair of arms (difference with a Welch 95% interval). `compare` now records its resolved spec in results.json (#105).
- `examples/kernelbench`: `evaluate_heldout(path, seed)`. Every input set (checks, stale check, timing) comes from a seed range the search never used. A GPU host whose `eval_kb.py` predates this gives `evaluator_failed`; re-run `prepare.py` (#105).
- `oe-bedrock bestofn` records the model each sample was drawn from (`model` in `samples.jsonl`). `compare` takes `hit: <score>` and reports per-model hit rates of best-of-N arms with 95% Wilson intervals. On L2-50 the per-model rate had only been inferred by a fit (#102, #45).
- `examples/kernelbench/config_sonnet.yaml` and `config_haiku.yaml`: single-model configs for per-model arms. With Haiku only on L2-50, evolution reached the rewrite on every seed (107.5×), against best-of-N at 65.8 ± 30.9× (#45). On L2-12 at 3 seeds, evolution reached 0.960 ± 0.041 of the bar, against 0.649 for best-of-N with the mix and 0.660 with Sonnet only (#43).
- `docs/field-guide.md`: using OpenEvolve well, with measured numbers. It covers what to expect, selection on noise, headroom checks before evolving, evaluator setup, costs and operational lessons. Every claim links to its issue (#40).
- `examples/kernelbench/roofline.py`: per-problem headroom against a bound from measured copy bandwidth and fp32 matmul rate. On the RTX 5090 the level-2 median is 1.45×. `level2_50` is 122×; there evolution and best-of-N both reached about 100× the bar with one exact algebraic rewrite, at 50 calls and at 5–10 calls. Whether a call found it depended on the model: about 0.79 per call for Sonnet 5.5, about 0 for Haiku 5.5 (#45).

### Fixed
- `oe-bedrock compare`: without `verify_seeds` the verified rate showed 0%. It is now blank, since nothing was verified.

## [0.3.0] - 2026-11-28

### Fixed
- `oe-bedrock compare`: when the config's `checkpoint_interval` didn't divide the iteration count, the run's last iterations came after its last checkpoint, which is what `verify` reads, so they were never verified. `compare` now sets the interval to the iteration count in that case (#53).
- `oe-bedrock verify` retries an evaluator failure on a held-out evaluation, and never counts it as a rejection. With injected faults it had rejected correct programs (#53, #47).
- `examples/kissat`: a Kissat option the solver rejects no longer scores as a
  wrong answer. `KISSAT_EVAL_OPTIONS` is checked against the pinned Kissat's
  `options.h` (name and numeric range) before any run. If Kissat still refuses
  its command line, the evaluation is `evaluator_failed`. In #59,
  `--restartmargin=30` (the range is 0–25) had been reported as wrong answers
  on every instance (#73).
- Provider: when several calls to a new model were in flight and Bedrock
  rejected a field (e.g. `temperature` on Claude 5.5), only the first call
  adapted. The others raised, because the quirk was already learned when they
  got the same rejection for their older request. They now retry, at most 8
  adaptations per call; the quirk is still learned and logged once. This hit
  any OpenEvolve run with concurrent LLM calls on a model's first use.

### Added
- `oe-bedrock nulls`: the two numbers a held-out claim has to clear (#42).
  - **Seed null:** the range of held-out means of no-change programs, the initial program included. Replicates come from the evaluator's optional `evaluate_null(path, seed, replicate)`, or else the initial program at shifted seeds.
  - **Compute-matched bar:** best-of-k of the initial program at k times its cost, from the optional `evaluate_bar(path, seed, k)`.
  - `verify --nulls nulls.json` marks each program above or inside the null, and above, inside or below each bar by a paired 95% interval over the same seeds. `compare` takes `nulls:` and reports the shares.
  - `qiskit_routing` defines both hooks. At held-out seeds 0–3: null range 0.988–1.000, best-of-2 1.0138 at 1.77× CPU, best-of-3 1.0220 at 2.58×.
- `oe-bedrock bestofn` and `kind: bestofn` arms in `compare`: N independent samples on OpenEvolve's prompt for the initial program, with the same config, diff handling, evaluator and per-sample model draw as a run, and no population (#53, #43). On Qiskit at 3 seeds and 200 calls, evolution beat it on held-out by 0.007 (1.0127 vs 1.0055).
- `compare`: the winners' held-out metrics as columns (`report:`, default `[cpu_ratio]`); arms run seed-major, so load drift falls on every arm alike (#53).
- `oe-bedrock compare arms.yaml`: named arms at equal budget, the same iterations and seeds, differing only by config file and environment (#53).
  - Each winner is verified on held-out data. One table per arm, mean ± sd over seeds: best training score, held-out score, verified rate, LLM calls and $, $ per verified improvement, duplicate rate, and repeat-failure rate.
  - `OE_BEDROCK_OUTCOMES=1` logs every evaluation's outcome and whitespace-normalised code hash without changing the run. Outcome lines from fitness integrity carry the hash too.
- `experiments/two_level/numpy_standin`: the two-level stand-in, with real timing (#61).
  - **Operation:** a fixed specification, `C = relu(A @ B + b)` in float64. Its tolerance class (1e-9 × output scale) is part of the specification and is not a setting (#71).
  - **Structures:** `unfused`, `tiled_fused` and `tiled_k`. Each has a declared parameter space and an `emit(shape, params)`.
  - **Timing:** in a fresh process with BLAS/OpenMP/vecLib threads pinned to one; candidate and reference are timed alternately, and each configuration gets a timing interval.
  - **Planted defects:** a skipped tile, a dropped bias, wrong only at the largest shape, a float32 cast, and zeros.
  - **Noise floor:** the reference against itself across 10 processes has sd 0.20% (range 0.6%) pinned, against 1.51% (range 5.5%) unpinned.
- `openevolve_bedrock.tuner`: the two-level search's inner tuner (#64).
  - Searches a declared parameter space with no model, behind an interface an external tuner can replace.
  - Two tuners: random search (without replacement), and a genetic algorithm (tournament selection, uniform crossover, grid-neighbour mutation, constraint repair, one elite).
  - The budget counts distinct evaluations, so the two compare at equal cost.
  - The GA beat random search at equal evaluations on all three test spaces, so it is the default:
    - stand-in, 40 evaluations: 100% vs 50% of runs within 0.5% of the optimum;
    - the #58 Qiskit table, 40 evaluations: 94% vs 70%;
    - an 8-parameter coupled probe, 320 evaluations: 72% vs 0%.
- `oe-bedrock verify`: re-scores a run's best distinct programs on held-out cases at several seeds through an optional evaluator hook, `evaluate_heldout(program_path, seed)`.
  - Reports per-seed scores, the mean with a 95% t-interval, and the shrinkage from training. A program failing held-out correctness is reported as rejected.
  - Hooks for the stand-in and `qiskit_routing`.
  - On #30 run 2 it reproduces the hand-computed result: winner 1.0203 on training, 1.0050 on held-out.
  - The stand-in's held-out shapes now have the same count and total length as its search shapes, so both share the optimum (1.821) and shrinkage measures selection only (#41).
- **Fitness integrity** (`OE_BEDROCK_FITNESS_INTEGRITY=1`, off by default).
  - Every evaluation is classified as `scored`, `candidate_failed` or `evaluator_failed`, and each attempt gets a `kind: "outcome"` ledger line.
  - Evaluator failures are retried (`OE_BEDROCK_EVAL_RETRIES`, default 2), then the candidate is skipped instead of archived at 0.
  - `SpawnPool`, KernelBench's no-result path and the stand-in flag `evaluator_failed: 1.0`.
  - On the stand-in at 10% injected faults, the final archive had 1, 2 and 0 programs scored differently from their fault-free score over 3 seeds without it, and 0, 0, 0 with it (#47).
- **Evaluator self-test** (`oe-bedrock selftest`, or `OE_BEDROCK_SELFTEST=1` on `run`).
  - The reference must score, and null and planted candidates must fail; the run aborts otherwise.
  - Reports the false-accept rate, and records it in the ledger.
  - Planted sets for the stand-in, `qiskit_routing` and KernelBench `level1/19_ReLU`. All three evaluators measured 0% false accepts (0 of 5, 0 of 4, 0 of 5). Deliberately weakened stand-in evaluators measured 80% and 100% (#48).
- **`openevolve_bedrock.standin`.** A CPU stand-in evaluator (masked softmax + bias with a CONFIG whose cost has a known optimum, seeded noise, held-out shapes, injectable faults, planted defects) and `provider: oeb-fake`, a deterministic fake model logged in the ledger. With these, the search-quality capabilities (#57) are tested and A/B'd with no AWS account (#46).
- `examples/kernelbench/`: evolve a CUDA or Triton kernel for one KernelBench
  problem. Its score is relative to the fastest of PyTorch eager, `torch.compile`
  and `torch.compile(mode="max-autotune")` in the same GPU process.
  - Checks: KernelBench's static checker with its warnings as errors, plus bans
    on `torch.compile`, dynamo, inductor, private `torch._` APIs and TF32.
    Correctness on 3 fresh input sets, and runtime checks for input mutation,
    aliasing and stale results.
  - Evaluation runs on a GPU host over SSH (`KB_HOST`), in a container with no
    network.
  - Calibration: timing nulls of 0.01–0.02% median on an RTX PRO 6000 Blackwell;
    `torch.compile` alone is 1.13× (L1) and 1.45× (L2) over eager on an RTX
    5090 (#29).
- `examples/qiskit_routing/`: evolve a Qiskit 2.6 transpiler pipeline for IBM
  Torino. The score is the geomean CZ ratio against preset level 2 on 71
  Benchpress training circuits at 2 seeds. Every output is checked for basis
  and connectivity, and by random-input simulation for equivalence (up to 20
  active qubits). A 2× CPU cap applies. Candidates run in a separate Qiskit
  interpreter (`QISKIT_EVAL_PYTHON`, `-I`). A screen at 4 seeds gave a null
  spread of ±0.006, and best-of-2 seeds as the compute-matched bar at 1.016
  heldout (#30). A 50-iteration run ($0.52 of LLM, local) rebuilt level 3:
  heldout 1.009 at 1.67× CPU, below best-of-2's 1.019.
- `examples/qiskit_routing`: `QISKIT_EVAL_MAX_PRESET` and `config_no_l3.yaml`.
  A 200-iteration run without level 3 ($2.11) found a new composition
  (resynthesis loop, deep VF2 layout, Sabre fallback). It scored 1.020 on
  training at 2 seeds but 1.005 on heldout at 4 seeds, below level 3 and the
  best-of-2 bar (#30).

### Changed
- `examples/kissat/config_mode.yaml`: the prompt said the per-mode averages
  had an `.initialized` field next to the glue fields. In fact `.initialized`
  belongs to `solver->averages[i]` and each glue field is a `smooth` with
  `.value`. In the #28 run, 1 of 50 candidates failed to build on this.
- `examples/kissat/README.md`: the mode-switching evolution result (#28); none
  of the top four beats the seed nulls on heldout. Also notes on pool
  idle timeout, TTL and cost limit for long evaluations.

## [0.2.0] - 2026-11-04

### Added
- `examples/kissat`: `KISSAT_EVAL_SPLIT_FILE` selects the instance list, and
  `mixed_split.jsonl` is a second one: 148 main-track instances from 32
  families (83 SAT / 65 UNSAT) that stock solves in 10–200 s, halved into
  train and heldout by family and answer. Its stock numbers are in
  `mixed_split.stock_ticks.json` (cap 1200 s). `prepare.py --stock-ticks`
  writes that file, and `remote.py baseline:SET` measures it on a pool worker.
  On it, none of six restart policies that did well on Hamiltonian is
  distinguishable from stock (#13).
- `examples/kissat/mixed_frontier_split.jsonl`: the mixed split plus 45
  instances stock fails in 300 s but a 2024 competitor solves in 300 s, so a
  candidate can gain instances as well as lose them. A split row may set its own
  conflict `budget`. A stock run that ends at it is recorded as
  `budget_reached`, and an unsolved instance then costs twice stock's ticks
  there. Six policies score 1.01–1.26 on it, and stock with only its seed
  changed scores 0.93–1.17, so none of them is distinguishable from chance (#13).
- `examples/kissat`: `KISSAT_EVAL_SEEDS` runs each instance at several Kissat
  seeds and pools the runs, each against stock at the same seed. Stock at seeds
  0–3 is in `mixed_frontier_split.stock_ticks.json` (`hash@seed`). Four seeds
  cut the null spread from 0.07–0.17 to 0.03–0.05, and with that no restart
  policy tested differs from stock (#13).
- `examples/kissat`: a second target, the mode-switching policy:
  `initial_program_mode.c` (Kissat's `src/mode.c` with an EVOLVE-BLOCK) and
  `config_mode.yaml`, chosen by `KISSAT_EVAL_SOURCE=mode.c`.
  `KISSAT_EVAL_OPTIONS` passes extra Kissat flags to candidate runs for
  screening. In a nine-variant screen at 4 seeds, mode and rephasing changes
  moved the score by 3–9 null sd, with family-dependent sign, and a per-family
  mode choice made on train scored 1.046 on heldout against 0.988 for nulls (#13).
- `examples/kissat`: the system message tells the model that the programs shown
  are already evaluated and asks for a different modification. Copies of the
  best program in a 60-iteration run's final population fell from 19 to 2.
  `KISSAT_EVAL_REPEATS=penalize` scores exact repeats 0; distinct programs rose
  from 18 to 34 of ~45 (#13).
- `examples/kissat`: results are cached by the candidate's C token sequence,
  ignoring comments and spacing (`KISSAT_EVAL_CACHE`). In a 60-iteration
  pool run, 30 of 59 evaluations were repeats answered from the cache, and
  wall time per iteration fell from 39.2 s to 14.8 s.
- Pool evaluation ledger lines record when each task ran: `started_at` /
  `ended_at` from spawn's completion record, `run_s` (time on the worker),
  `wait_s` (time queued), `submitted_at` and `instance_type`. `eval_s`
  (submit to result) includes queue time, so worker utilization comes from
  `run_s`. `oe-bedrock cost` reports both, and `--json` gains
  `evals.worker_seconds`.
- `openevolve_bedrock.pool.SpawnPool`: run an evaluation on a spore.host
  `spawn pool` worker. The problem directory is staged as a content-addressed
  bundle, each candidate submitted as a TaskSpec, and `metrics.json` read back
  from S3. Configured by `OE_BEDROCK_POOL_*`. Each evaluation adds a
  `kind: "eval"` ledger line with spawn's `cost_estimate`, and `oe-bedrock cost`
  reports evaluation $ apart from LLM $ (#1).
- `examples/kissat/evaluator_pool.py` and `remote.py`: the Kissat evaluation on
  a Graviton pool. Workers build Kissat once and score against the committed
  `stock_ticks.json`.
- `examples/kissat/`: evolve Kissat 4.0.4's restart policy on 24
  Hamiltonian-cycle instances from the SAT Competition 2024 main track. Fitness
  is PAR-2 in Kissat's deterministic `search_ticks` relative to stock, with a
  per-instance conflict budget, so a score is the same on every run and machine.
  Wall-clock PAR-2 is reported too, and is the fitness with
  `KISSAT_EVAL_METRIC=time`. Every SAT witness is verified, a wrong answer,
  crash, build failure or forbidden code in the EVOLVE-BLOCK scores 0, and a
  two-stage cascade is included. `prepare.py`
  builds the pinned Kissat, downloads the instances from GBD and measures the
  stock baseline for each instance set. The split was chosen from a Graviton4
  calibration of all 400 main-track instances (#13).
- `oe-bedrock run --budget-usd X --pricing FILE` (or `OE_BEDROCK_BUDGET_USD` /
  `OE_BEDROCK_PRICING`): no new iterations once the priced ledger reaches $X;
  in-flight ones finish and are recorded. (#11)
- `bench/matrix.py --target-score` / `--budget-usd`, passed to every run.

### Changed
- `OE_BEDROCK_POOL_POLL` defaults to 3 s (was 10): the median time from a
  task ending to its result being seen fell from 6.8 s to 3.1 s.
- The per-iteration reseed of the model sampler is skipped on OpenEvolve
  0.4.1 and later, which reseeds per iteration itself (`LLMEnsemble.reseed`,
  upstream #559). On 0.4.1 ours was overridden anyway, and the spawn test,
  which predicted counts from our hash, failed there. The test now predicts
  from whichever derivation is active (#5).
- `bench/matrix.py`: `--threshold` takes several values, with `iter@T` and
  `usd@T` columns per value, blank if not reached; adds a `best@N` column; and
  writes `curves.csv` (best-so-far against cumulative $ per checkpoint) next to
  `results.csv`. Both are rebuilt from the run dirs on every invocation;
  `--rescore` re-scores without running. Finished runs are reused, so an
  interrupted matrix resumes. Generated configs checkpoint every 5 iterations.

### Fixed
- Pool evaluation: `OE_BEDROCK_POOL_TIMEOUT` counts only time running on a
  worker. Before, it counted from submit, so with more tasks queued than
  workers, the later ones returned "no completion record" and scored 0 while
  still running and billed. Each task now writes `<staging>/started/<task>` as
  its first command. Time waiting in the queue is bounded separately by
  `OE_BEDROCK_POOL_QUEUE_TIMEOUT` (default 24 h), and a task that never starts
  is recorded as `queue_timeout` (#24).
- After an early stop (`--target-score` or budget), the last checkpoint is
  saved at the iteration where the run stopped. OpenEvolve labelled it with
  the maximum iteration, so `iter@T` and the curves read a run that stopped at
  57 as reaching its best at 100. (#11)
- `bench/matrix.py` treats a run with a clean `run_meta.json` as finished (a
  run stopped early has no final checkpoint), and moves an interrupted run's
  dir aside instead of appending to its partial ledger.
- `examples/circle_packing/requirements.txt` (scipy, matplotlib), copied from
  upstream. Without it, candidates using `scipy.optimize` scored 0, which
  capped circle packing runs below upstream's result.
- `bench/matrix.py --variant` accepts model ids containing `:`
  (`openai.gpt-oss-120b-1:0:1.0`); the weight now follows the last `:`.

## [0.1.0] - 2026-10-28

### Added
- `provider: bedrock` for OpenEvolve ≥ 0.4.0, registered on import through
  OpenEvolve's `_PROVIDER_REGISTRY`.
- Converse transport (`api_base: aws://<region>`): boto3/SigV4 or Bedrock API
  key; cross-region inference-profile ids; system-message cache point.
- OpenAI-compatible transport (`api_base: https://…`) for `bedrock-mantle` and
  `bedrock-runtime/openai/v1`. Never sends `seed` or `top_p: null`. Without
  `api_key` or `AWS_BEARER_TOKEN_BEDROCK` it mints short-term Bedrock API keys
  from the AWS credentials, re-signed every 15 minutes. Records
  `cached_tokens` and `cache_write_tokens` separately from input. Strips
  gpt-oss's leading inline `<reasoning>` span. Reports a wrong base path
  ("isn't supported on this route") as such.
- The transport is chosen per model, so one ensemble can mix Converse, Mantle
  and `bedrock-runtime` Chat Completions models (`llm.models[].api_base`).
- Any Bedrock text model from any vendor (#6). Models disagree on what a
  request may contain, so the provider sends the current-generation shape and,
  when Bedrock rejects a field, adapts for that model and remembers: drops the
  cache point or `temperature`/`top_p`; switches Claude thinking between
  adaptive (`output_config.effort`) and `budget_tokens`; moves reasoning effort
  between `reasoning_effort`, `reasoning.effort` and none; switches
  `max_tokens` to `max_completion_tokens`.
- `reasoning_effort` maps to Claude adaptive thinking and to other vendors'
  reasoning effort.
- Per-iteration reseeding of the ensemble's model sampler from
  `(llm_seed, iteration)`, because upstream seeds every worker identically
  (algorithmicsuperintelligence/openevolve#554). Draws stay reproducible and
  become independent across workers. Left alone with `random_seed: null`. (#3)
- Throttle-aware retry with jittered exponential backoff; throttles counted.
- JSONL usage ledger (tokens incl. cache read/write, latency, attempts,
  throttles, stop reason), `O_APPEND`-safe across OpenEvolve worker processes.
- `oe-bedrock` CLI: `run`; `models` (profile-only models, lifecycle,
  vendor-prefix match, text-only profiles unless `--all`); `check`
  (`--cache-probe` sends a ~5K-token system prompt twice); `cost`
  (`--threshold` for $-to-result); `install-hook`.
- `bench/matrix.py` ensemble-mix × seed experiment runner → CSV, with a
  `realized_mix` column from the ledger.
- Examples: circle packing (n=26) and function minimization, on Claude Haiku
  and Sonnet 5.5; `pricing.example.yaml` for current models.
- Tests: 50 unit tests with fake clients; one offline end-to-end run with
  process-parallel workers under the spawn start method against a fake Mantle
  server.

### Verified live (us-west-2, us-east-1; #2)
- Converse: 25 models from 13 vendors, with and without `reasoning_effort`;
  cache reads and writes on Claude; a 10-iteration `function_minimization`
  run priced by `oe-bedrock cost` ($0.016).
- OpenAI-compatible, with minted keys: gpt-oss, Qwen, GLM, Devstral and
  GPT-6.1 Sol on Mantle and `bedrock-runtime`; GPT-6.1 Sol cache writes and
  reads; one ensemble mixing Converse, Mantle and `bedrock-runtime` models.

[Unreleased]: https://github.com/scttfrdmn/openevolve-bedrock/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/scttfrdmn/openevolve-bedrock/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/scttfrdmn/openevolve-bedrock/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/scttfrdmn/openevolve-bedrock/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/scttfrdmn/openevolve-bedrock/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/scttfrdmn/openevolve-bedrock/releases/tag/v0.1.0
