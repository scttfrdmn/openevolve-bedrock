# Field guide: using OpenEvolve well, with measured numbers

This guide covers what to expect from an OpenEvolve run, how to tell a real gain from
noise, and what it costs. It is based on the runs in this repo, from October to November
2026. Each claim links to the issue with its data. The models were Claude Haiku 5.5 and
Sonnet 5.5 on Bedrock, and OpenEvolve was 0.4.0. Results on other problems will differ; the
method carries over.

## 1. What to expect

| problem | best evolved, held-out | the bar it had to beat | outcome |
|---|---|---|---|
| Kissat restart and mode policy ([#13], [#28]) | 0.981 | seed nulls 0.92–1.00; bar 1.06 | inside the nulls |
| Qiskit transpiler pipeline, 3 seeds ([#43], [#42]) | 1.0127 at 1.50× CPU | best of 2 seeds: 1.0138 at 1.77× CPU | level with the bar, not above it |
| KernelBench L2-12, GEMM + multiply + LeakyReLU ([#29]) | 0.978 × `torch.compile` (1.12× eager) | `torch.compile` = 1.0 | 2% below |
| KernelBench L2-50, ConvTranspose3d + scale + AvgPool + bias, 3 seeds ([#45]) | 101.5 ± 4.1 × the bar | best of eager / `torch.compile` = 1.0 (11.48 ms) | about 100× above, and so is best-of-N |

On the first three, nothing beat the simple baseline. They are mature, tuned systems, and the
headroom measured before evolving was small:
- **Kissat:** none beyond seed noise for restart policies (±5%). An oracle that switched
  whole modes by problem family reached 1.046 vs 0.988 held-out, but the evolved policies
  didn't recover it ([#13], [#28]).
- **Qiskit:** about 1–1.5%, most of it bought with compute ([#30]).
- **KernelBench L2-12:** `torch.compile` already fuses the epilogue onto cuBLAS. The only
  room left was beating cuBLAS's fp32 GEMM on one shape ([#29]).

L2-50 was picked for headroom before any LLM call. On the RTX 5090, its bar was 120× above a
bound from measured memory bandwidth and matmul rate (`examples/kernelbench/roofline.py`,
[#45]). Every winner used one exact rewrite that PyTorch doesn't do: a stride-2 transposed
convolution followed by 2×2×2 average pooling is a single 2×2×2 convolution. The kernel then
runs at about 80% of the memory bound.

**The loop does add something over independent sampling.** Best-of-N means the same
models, prompt and number of LLM calls, but every sample starts from the initial program,
with no population and no feedback (`kind: bestofn` in `oe-bedrock compare`).

| problem | evolution | best-of-N | equal |
|---|---|---|---|
| Qiskit, 3 seeds, 200 calls ([#43]) | 1.0127 ± 0.0020 | 1.0055 ± 0.0021 | calls; LLM $2.14 vs $2.06 per run |
| KernelBench L2-12, 1 seed, 50 calls ([#43]) | 0.978 | 0.662 | calls; LLM $2.97 vs $0.86 |
| KernelBench L2-12, 3 seeds, 50 calls ([#43]) | 0.960 ± 0.041 | 0.649 ± 0.017; Sonnet only 0.660 ± 0.003 | calls; LLM $2.97 vs $0.86 / $1.65 |
| KernelBench L2-50, 3 seeds, 50 calls ([#45]) | 101.5 ± 4.1 | 104.6 ± 2.6 | calls; LLM $2.38 vs $1.50 per run |

- On Qiskit, evolution was ahead on every seed. Its winners raised Sabre trial counts
  past what a single sample proposes, at more CPU (1.50× vs 1.33× level 2).
- On KernelBench L2-12, it reached 0.84 by iteration 3 and refined that into a tiled,
  double-buffered SGEMM with stream-K. Best-of-N's kernels clustered within 0.03 of one
  another: the same first attempt, repeated.
- At 3 seeds, evolution passed 0.9 on every seed, at iterations 21–34. None of 300 best-of-N
  samples did, with either the mix or Sonnet 5.5 alone. A stronger model per call doesn't
  replace the loop when the gain takes many building steps.

- On L2-50, about 40% of independent samples found the rewrite, and the first did so within
  3 samples on every seed. Best-of-N matched evolution at 63% of the cost. At 5 and 10 calls
  over 10 more seeds, the two still tied: 10/10 runs found it for evolution, 9/10 for best-of-N.
- On L2-50 the model decided it. Hits per best-of-N run tracked the number of Sonnet 5.5
  calls (correlation 0.99). A fit gives about 0.79 per call for Sonnet and about 0 for Haiku 5.5
  ([#45]). The 0.5/0.5 mix spent half its calls on a model that rarely found the rewrite.
- **With Haiku alone, the loop did help.** Haiku found the full rewrite in 2 of 150 single
  calls. Evolution with Haiku reached it on every seed by iteration 4–8: 107.5 ± 4.1× against
  best-of-N's 65.8 ± 30.9×, at $0.27 per run. That is about 1/5.5 the cost of Sonnet's one-shot
  result ([#45]). The loop pays where the model is weak or cheap, as well as where the gain
  takes many steps.

The loop does best where a good program takes several building steps, or where a cheap model
finds the key step only rarely. It adds nothing where
the win is one step that a single sample often finds, whether a parameter change (Qiskit,
where a tuner with no model does as well, [§3](#3-before-evolving-measure-the-headroom)) or one
insight (L2-50). Headroom and a loop advantage are different things: headroom says how much
there is to find, best-of-N says whether finding it needs the loop.

## 2. The main failure: selection on noise

A run's best training score is the maximum of hundreds of noisy scores, so it shrinks on
data the search never saw. Every result above needed a held-out check:

- **Qiskit run 2** ([#30], [#41]): 1.020 on 2 training seeds → 1.015 at 4 seeds → 1.005
  on held-out circuits. Best-of-N shrinks the same way, −0.021 against evolution's −0.015
  ([#43]). The effect comes from picking a maximum, not from the loop.
- **Kissat** ([#28]): best training 1.0957, held-out 0.981. The training null maximum was
  1.107, so the "win" was inside the noise from the start. Training rank didn't carry over
  to held-out.
- **Qiskit, one seed vs three** ([#43]): with one seed per arm, evolution and best-of-N
  differed by 0.002 ("no difference"). At three seeds the difference was 0.007, about 3.5
  between-seed sd. One seed per arm decides nothing.

What to do:
1. Keep a held-out split, and define `evaluate_heldout(program_path, seed)` in the
   evaluator.
2. After a run, `oe-bedrock verify OUTPUT_DIR --evaluator EVAL --initial PROG` re-scores the
   top programs at several seeds and reports the shrinkage.
3. Compare arms over at least 3 seeds (`oe-bedrock compare`).

## 3. Before evolving: measure the headroom

Four numbers, all cheap compared with a run:

1. **Seed null**: how far a no-change program moves between seeds.
   `oe-bedrock nulls INITIAL EVAL` ([#42]). On Qiskit at seeds 0–3 the null range is
   0.988–1.000. The initial program scores exactly 1.000 because it is the reference, and
   seed-shifted copies of it score 0.988–0.994. So the null range has to include the
   initial program.
2. **Compute-matched bar**: the initial program run k times, keeping the best, at k× its
   cost. A gain that costs k× the compute has to beat it. Qiskit: best of 2 is 1.0138 at
   1.77× CPU, best of 3 is 1.0220 at 2.58×. The bar is noisy too (per seed 1.009–1.024), so
   `verify --nulls` compares per seed, paired.
3. **A tuner over a declared parameter space, with no model** (`openevolve_bedrock.tuner`).
   Have a model list the tunables without showing it the winners ([#60]). On Qiskit, random
   search over the declared Sabre space reached each known winner in a median of 3–5
   evaluations, against 9–183 for the LLM runs. It found 1.012 held-out at about 1.0× CPU
   for $0 ([#58]). The genetic tuner beat random search on every test space, so it is the
   default ([#64]).
4. **Best-of-N at the same number of calls**: the bar for the loop itself ([#43]).

How much of the spread is structure and how much is parameters decides where search
should go ([#68]).
- **Qiskit:** 90% of the variance of log score was within a structure (parameters) and
  10% between structures.
- **NumPy stand-in:** 40% within, 60% between. There was also a rank reversal: one
  structure looked worse at its defaults and better once tuned.

So tune every structure before comparing structures.

## 4. Setting up a problem

**Use a deterministic metric where one exists.** Measured noise floors:
- Kissat solver ticks: seed nulls 0.92–1.00, sd 0.03 ([#28]).
- Qiskit CZ counts: single-seed nulls 0.983–1.009, about 10× tighter than Kissat's ([#30]).
- NumPy stand-in wall time: sd 0.20% with BLAS threads pinned to one, 1.51% unpinned ([#61]).
- GPU timing ([#29]):
  - memory-bound kernels repeat to ≤ 0.07% on an L40S;
  - GEMM kernels vary 3–7% between rounds;
  - an RTX PRO 6000 Blackwell gives 0.01–0.02% median and 0.15–0.9% at p90;
  - an RTX 5090 gives a p90 of 1.6–1.7%.

**Choose the baseline before the run.** The same KernelBench kernel is a 1.12× "win"
against eager and a 2% loss against `torch.compile` ([#29]). The KernelBench evaluator
scores against the fastest of eager, `torch.compile` default and max-autotune.

**Check that the evaluator can tell good from bad.** `oe-bedrock selftest` ([#48]) scores
the reference and must reject every null and planted defect. The planted sets for the
stand-in, Qiskit and KernelBench ReLU measured 0% false accepts.

**Reward-hacking checks seen working:**
- **KernelBench:** its static checker with warnings as errors, plus bans on
  `torch.compile`, TF32 and private APIs. At run time: fresh random inputs, input
  mutation, aliasing and stale results ([#29]). In best-of-N, 4 of 50 samples tried TF32
  and 1 tried `pass`; all were caught.
- **Qiskit:** equivalence by simulation, and a source check against imports, I/O and
  `approximation_degree` ([#30]).

**Keep evaluator failure separate from candidate failure.** A lost pool worker or a GPU
host with no answer would otherwise be archived as a candidate scoring 0.
`OE_BEDROCK_FITNESS_INTEGRITY=1` retries those and skips the candidate ([#47]). On the
stand-in at 10% injected faults, it brought the number of archived programs scored
differently from their fault-free score from 1, 2 and 0 per seed to 0, 0 and 0.

**Validate solver options against the solver.** Kissat rejected `--restartmargin=30`
(range 0–25), and the evaluator scored the rejection as a wrong answer on every instance
([#73]). It now checks names and ranges against Kissat's `options.h`.

## 5. Costs

| problem | where it was evaluated | iterations | LLM $ | evaluation $ | wall |
|---|---|---|---|---|---|
| Qiskit ([#30], [#43]) | this Mac | 200 | 2.03–2.20 | 0 | about 1.5 h |
| KernelBench L2-12 ([#29]) | RTX 5090, local | 50 | 2.97 | 0 | about 50 min |
| Kissat ([#28]) | 8 × r8g.8xlarge pool | 50 | 0.67 | 119.20 (63 worker-h) + 8.03 held-out | 9.3 h |

- **LLM cost** is about $0.01 per iteration for small diffs (Qiskit) and $0.06 for full
  rewrites of a long kernel (KernelBench), with Haiku/Sonnet 5.5. Qiskit weighted the
  models 0.8/0.2 and KernelBench 0.5/0.5.
- **Evaluation cost dominates when evaluation is remote.** For Kissat it was 99% of the
  total.
- Caching repeats and running 8 evaluations in flight took Kissat from 117 s per iteration
  on one machine to 14.8 s, and the pool cost to $0.022 per iteration ([#1], the Kissat
  README).
- **Cloud GPU:**
  - a g6e.xlarge probe cost $0.19 ([#29]);
  - calibrating all 200 KernelBench references on a g7e.8xlarge took 44 min, $4.05;
  - on-demand g6e capacity was unavailable in three regions when tried. Find capacity
    with a watcher (lagotto) rather than by hand.
- Spend the LLM budget after the headroom checks in §3. On Qiskit they cost $0 and show,
  before any LLM spend, that a tuner reaches what evolution reached.

## 6. Operational lessons

- **OpenEvolve evaluates the initial program before iteration 1.** On Kissat that took 78
  min. Set the pool's idle timeout above one stage-2 evaluation, or idle workers terminate
  before the iterations start ([#28]).
- **Set the pool TTL and cost limit to cover the run plus the held-out checks.** A worker
  that reaches either is terminated mid-task, and that task's result is lost. In [#28] a
  10 h TTL ended a worker during the held-out check.
- **Set `--visibility-timeout` above one evaluation**, or the queue hands the task to a
  second worker.
- **`--budget-usd` caps LLM spend only.** Pool spend is bounded by spawn's per-worker
  `--cost-limit`: 8 workers at $20 is a $160 ceiling ([#28]).
- **Make concurrent first calls to a new model only with the provider fix** ([#39],
  released in 0.3.0). Before it, when Bedrock rejected a field, only the first in-flight call adapted
  and the others raised.
- **OpenEvolve writes a checkpoint only every `checkpoint_interval` iterations.** When
  the interval doesn't divide the run, the last iterations are never in a checkpoint, and
  `verify` reads the last one. `compare` sets the interval to fit ([#53]).
- **Run comparison arms interleaved by seed** (`compare` does this), so load changes on a
  shared machine fall on every arm alike.
- **GPU hosts are shared.** Coordinate handoffs, and time the reference on the same host
  and in the same task as the candidate. Timings don't carry across machines.

## 7. The multi-problem study: when the loop pays

A preregistered study ([#92], [#101]) ran evolution against best-of-N on 14 KernelBench problems.
- **The sample:** 12 drawn at random, stratified by measured headroom, plus the two calibration cases.
- **The arms:** Sonnet 5.5 alone and Haiku 5.5 alone, 3–5 runs × 50 calls.
- **Scoring:** every winner re-measured fresh at held-out seeds.
- **Cost:** \$449.71 LLM; all 228 runs passed a validity check.

Over the 24 validation pairs:
- **12 WINs for the loop:** evolution − best-of-N gaps of +0.09 to +0.81 of the bound.
- **7 TIEs, 5 INCONCLUSIVE.**
- **No pair where the loop was significantly worse.**

The loop won where best-of-N plateaued well below the bound, and tied where best-of-N already
reached it.

A pre-run screen predicted the outcome in 10 of 12 scored pairs. So did one number alone: WIN iff
best-of-N's best is ≤ 0.7 of the bound. The screen's plateau, stepping-stone and noise terms added
nothing, and its preregistered criteria (b) and (e) were refuted. One problem (L2-93) defeated
every rule: both arms stayed near 0.15 of the bound.

**Phase 2b** froze that headroom rule and scored it on four problems outside KernelBench, with
8 pairs. The problems:
- a list-scheduling heuristic against CP-SAT (qsched case 2);
- an MXFP4 decode GEMV (U 8.2) and a sliding-window GQA decode (U 2.95) on an RTX 5090;
- a 27-point stencil in C on 16 CPU threads (U 14.5).

Results ([#92], \$246.29 LLM):
- **No WINs:** 4 TIE, 4 INCONCLUSIVE.
- **TIE calls:** all 3 scored ones were right.
- **WIN calls:** of the 3 pairs with best-of-N ≤ 0.7, the stencil with Sonnet tied, and the MXFP4 and
  stencil pairs with Haiku stayed inconclusive after 5 seeds.
- **Default screen rules:** declined to call those three; their stepping-stone probe was ≤ 0 on all
  of them.

The headroom there needed one large restructuring (a fused dequantising GEMV; temporal
blocking), not a series of fusions. Evolution found it in some seeds and not others.

**In practice:** run best-of-N with the model you'd use, at 30–60 samples, and compare its best
with a measured bound.
- If it's ≥ 0.8 of the bound, evolution won't pay (8 of 8 scored TIE calls across both phases).
- If it's ≤ 0.7, evolution paid in 11 of 14 KernelBench pairs and in 0 of 3 other pairs. Expect a
  win only if single children of good programs improve on their parents (the screen's probe), and
  budget seeds by the rule below. Evolution's results vary widely from seed to seed.
- A best-of-N curve still climbing at 30–120 samples was, in 7 of 8 KernelBench cases, a sign the
  loop would win.

**Phase 3** ([#129]) scored both rules on problems outside performance tuning, with Sonnet 5.5 and
Haiku 5.5 pairs:
- the 11-dimensional kissing configuration (integer vectors; bound 593, the best known);
- the same problem disguised by a random unimodular change of basis, so published constructions
  don't apply unless the model undoes it;
- a multigrid Poisson solver in C on 16 threads.

Its rule ("P3") is the headroom rule with the probe added on the WIN side. Over 5 scored pairs:

| rule | calls | correct | ended INCONCLUSIVE | no call |
|---|---|---|---|---|
| P3 | 2 | 2 | 0 | 3 |
| headroom only | 3 | 2 | 1 | 2 |

Where neither rule called, one pair ended WIN and one INCONCLUSIVE. The multigrid Sonnet pair (a TIE
call) was not run.

**Best-of-N can be recall.** On plain kissing, Sonnet's best-of-N reached 0.98 of the bound by
writing out published constructions, and the pair tied. Disguised, the same model's best-of-N
reached 0.04. Evolution then won by +0.54 of the bound: in every seed it found a lattice-reduction
step within 3–6 calls, and a child built the construction on it. On a well-known problem, measure
headroom on a disguised version, or the screen measures memory.

**Where the advantage comes from** ([#108], L2-12, Sonnet, 5 seeds).
- **Baseline:** evolution beat best-of-N by +0.23.
- **Noisy fitness:** evolution kept 72% of that lead when its fitness was noised at twice the
  improvement size.
- **No fitness signal:** it kept 66% when scores below 0.9 of the bound were reported as 0. No child
  reached 0.9, so parents were chosen with no fitness signal.
- **Reading:** about two-thirds of the lead came from revising earlier programs, and a third from
  fitness-guided selection.

**Against a classical tuner** ([#137]), a no-LLM search over the obvious parameters with the same 50
evaluations:
- **Kissing:** evolution beat the tuner by +0.31 to +0.37, and Haiku best-of-N tied it (+0.05,
  CI −0.03..+0.13).
- **Multigrid:** Haiku best-of-N and the tuner were level (−0.01).

On both problems Haiku best-of-N did no better than the sweep. Run the sweep first; it costs nothing
in LLM spend.

**Mixed models, at equal dollars** ([#138], L2-47).
- An 80/20 Haiku/Sonnet ensemble tied Sonnet best-of-N given the same spend (+0.01, CI −0.06..+0.09).
- Haiku evolution alone matched Sonnet best-of-N (q 0.24 vs 0.25) at a ninth of the cost
  (\$0.32 vs \$2.89 per run).

**Seeds** ([#136]). Stencil with Haiku was rerun at 20 seeds per arm, with all 40 winners re-measured
together.
- **Result:** the pair was a TIE (−0.006, CI −0.036..+0.023). The split seen at 5 seeds did not hold up.
- **Effect of seed count:** subsampling gave a decisive call 3% of the time at 5 seeds, 24% at 10 and
  81% at 15.
- **Rule:** estimate both arms' sd from 5 seeds and compute n₀ = t²(sd_evo² + sd_bon²)/0.05².
  Plan about 2·n₀ seeds per arm; here that is about 17.
- **Run a pair's arms interleaved in time.** Seeds 0–4 and 5–19 ran three days apart, and evolution's
  mean differed between the batches by 0.07 (post hoc, p 0.01), while best-of-N's did not.

**Budget** ([#134]). L2-12 and sliding-window attention were run with Haiku at 300 calls, 3 seeds per
arm. Each run's best after 10, 25, 50, 100, 200 and 300 calls was re-measured.
- **L2-12 (a WIN at 50 calls in phase 2a):** best-of-N levelled off at 0.56–0.58 of the bound from
  25 calls on. Evolution kept climbing, from 0.57 at 10 calls to 0.83 at 300. A_c was +0.09 at 50
  calls (not significant over 3 seeds) and +0.25 (CI +0.11..+0.39) at 300.
- **Attention (a TIE):** both arms stayed at 0.85–0.94 at every budget, and A_c stayed within ±0.03.
  One best-of-N seed reached 0.99 at 200 calls, so the remaining headroom could be reached; the loop
  didn't reach it more often.
- **Reading:** where best-of-N plateaus well below the bound, the loop's lead at 50 calls understates
  what more budget buys. Where best-of-N is near the bound, more budget doesn't create a lead.
- **What went wrong:** a hung candidate kept ceres's GPU busy for 28 h and inflated scores by up to 2×,
  differently for each program. `timeout` had killed only the docker client. Ten runs were repeated
  after the fix ([#148]): candidate containers are now named and force-removed.

**Hardware** ([#147], [#149]). Phase 2a found its pairs on two GPUs:
- an RTX 5090 (ceres): 9 problems;
- an RTX 4070 Ti SUPER (vesta): L1-12, L2-30, L2-47, L2-93 and L2-95.

All 14 problems' winners were re-measured on an H200, on the 5090, and (for the vesta problems) on
vesta, with U recomputed on each GPU.
- **Same GPU, a week or more later:** all 15 WINs and all 8 TIEs keep their outcome.
  - A_c moves by at most 0.023.
  - Per-program scores stay within 0.97–1.10 of phase 2a.
  - Rebooting ceres changed scores by under 1%.
- **Another GPU:** 12 of the 21 WIN pairs moved to a GPU other than the one they were found on keep
  WIN. All 21 keep A_c > 0, and no pair moved against the loop.

  | move | WINs kept |
  |---|---|
  | 5090 → H200 | 5/9 |
  | 4070 Ti SUPER → 5090 | 3/6 |
  | 4070 Ti SUPER → H200 | 4/6 |

  Per-program scores moved by 0.59–1.51× from the 4070 Ti SUPER to the 5090.
- **H200 against the preregistration:** 9 of 15 WINs held, which is partial against the thresholds
  of 12 and 7. Of the 6 WINs it lost:
  - 1 lost a program that fails on sm_90;
  - 1 (L2-49 Haiku) became a TIE;
  - 4 kept positive estimates whose intervals reach 0. Two of these, L2-30 Haiku and L2-95 Haiku,
    hold on vesta and are lost on both other GPUs.
- **Sizes changed:** L2-78 Haiku went from +0.81 to +0.50 on the H200, and L2-50 Haiku from +0.41 to
  +0.18. L2-22 and L2-95 with Sonnet grew.
- **Reading:** both arms selected on the GPU the pair ran on. The loop's advantage carries over to
  other GPUs in sign, but whether it stays significant, and its size, depend on the GPU the search
  timed on. Search on the hardware you will deploy to.
- **Re-measuring:**
  - Compare a run's scores only with scores from the same GPU.
  - U comes from a separately timed bar and the roofline's measured rates, and it moves more than
    scores do. L2-47 on vesta went from 3.15 to 2.64. A_c sizes scale with 1/U, so recompute U in
    the session whose sizes you report.
  - Time the bar with the evaluator's numerics. PyTorch leaves cuDNN TF32 on by default, and an
    early screen that kept the default timed L2-93's bar 5× too fast.

## 8. Checklist

1. A deterministic metric, or timing with a measured noise floor.
2. A held-out split and `evaluate_heldout`.
3. `oe-bedrock selftest`: 0 false accepts.
4. `oe-bedrock nulls`: the null range and a compute-matched bar.
5. The declared-space tuner on the obvious parameters, and best-of-N at small N
   (`oe-bedrock bestofn`), per model. If either reaches the bar or the bound, stop there.
6. Then `oe-bedrock compare` with an evolution arm and a `bestofn` arm, at 3 or more seeds,
   with `nulls:`.
7. Report the held-out mean against the null and the bar, with CPU or time cost, not the
   best training score.

[#1]: https://github.com/scttfrdmn/openevolve-bedrock/issues/1
[#13]: https://github.com/scttfrdmn/openevolve-bedrock/issues/13
[#28]: https://github.com/scttfrdmn/openevolve-bedrock/issues/28
[#29]: https://github.com/scttfrdmn/openevolve-bedrock/issues/29
[#30]: https://github.com/scttfrdmn/openevolve-bedrock/issues/30
[#39]: https://github.com/scttfrdmn/openevolve-bedrock/issues/39
[#41]: https://github.com/scttfrdmn/openevolve-bedrock/issues/41
[#42]: https://github.com/scttfrdmn/openevolve-bedrock/issues/42
[#43]: https://github.com/scttfrdmn/openevolve-bedrock/issues/43
[#47]: https://github.com/scttfrdmn/openevolve-bedrock/issues/47
[#48]: https://github.com/scttfrdmn/openevolve-bedrock/issues/48
[#53]: https://github.com/scttfrdmn/openevolve-bedrock/issues/53
[#58]: https://github.com/scttfrdmn/openevolve-bedrock/issues/58
[#60]: https://github.com/scttfrdmn/openevolve-bedrock/issues/60
[#61]: https://github.com/scttfrdmn/openevolve-bedrock/issues/61
[#64]: https://github.com/scttfrdmn/openevolve-bedrock/issues/64
[#68]: https://github.com/scttfrdmn/openevolve-bedrock/issues/68
[#73]: https://github.com/scttfrdmn/openevolve-bedrock/issues/73
[#92]: https://github.com/scttfrdmn/openevolve-bedrock/issues/92
[#101]: https://github.com/scttfrdmn/openevolve-bedrock/issues/101
[#45]: https://github.com/scttfrdmn/openevolve-bedrock/issues/45
[#108]: https://github.com/scttfrdmn/openevolve-bedrock/issues/108
[#129]: https://github.com/scttfrdmn/openevolve-bedrock/issues/129
[#134]: https://github.com/scttfrdmn/openevolve-bedrock/issues/134
[#136]: https://github.com/scttfrdmn/openevolve-bedrock/issues/136
[#137]: https://github.com/scttfrdmn/openevolve-bedrock/issues/137
[#138]: https://github.com/scttfrdmn/openevolve-bedrock/issues/138
[#147]: https://github.com/scttfrdmn/openevolve-bedrock/issues/147
[#148]: https://github.com/scttfrdmn/openevolve-bedrock/pull/148
[#149]: https://github.com/scttfrdmn/openevolve-bedrock/issues/149
