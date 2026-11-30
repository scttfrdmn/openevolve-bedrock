# NKI kernels on a shared trn2

Evolve an NKI kernel for AWS Trainium2 (issue #34). The first problem is RMSNorm, float32,
[8192, 4096]. It is scored against the same operation compiled by the Neuron compiler from
PyTorch, on the same NeuronCore.

There is no SSH to the trn2. The Mac (or any host with Bedrock access) and the trn2 talk through
an S3 queue:

```
Mac: OpenEvolve + evaluator.py ──put──▶ s3://<bucket>/oe/in/<gen>/<cand>.py (+ .json meta)
trn2: runner/oe_runner.py serve ──▶ compile, check, time ──▶ s3://<bucket>/oe/out/<gen>/<cand>.json, .done
```

## Files

| file | where it runs | what it does |
|---|---|---|
| `evaluator.py` | Mac | static check (imports, float32 only, an `@nki.jit` kernel), then the S3 round trip. No answer within `OE_NKI_TIMEOUT` is `evaluator_failed` (#47) |
| `runner/oe_runner.py` | trn2 | `setup`, `probe` (host-only), `smoke --core K`, `serve --core K --until UTC`, `pack` |
| `runner/eval_worker.py` | trn2 | one candidate: compile at each check shape, compare with the float64 reference, then time candidate, bar and copy kernel with nrtpy |
| `runner/problems/rmsnorm.py` | trn2 | the fixed operation, its tolerance class and its shapes |
| `runner/problems/copy_kernel.py` | trn2 | the bandwidth floor: moves x in and y out in the same tiles, with no compute |
| `runner/smoke/` | trn2 | a known-good and a known-bad kernel for `smoke` |
| `make_tarball.py` | Mac | builds `oe-runner.tar.gz` and its sha256 |
| `config.yaml` | Mac | OpenEvolve config: Sonnet 5.5, full rewrites, an NKI 0.7 API sheet in the prompt |

## Fitness

    combined_score = bar_ms / candidate_ms

- **Bar:** `torch.compile(backend="neuron")` of the same operation written op by op, compiled
  once per shape. Both NEFFs are timed with nrtpy `mode="device"` on the same core, alternated
  A B B A A B.
- **Floor:** the copy kernel's latency. `roofline_fraction` = copy_ms / candidate_ms.
- **Fixed before any search (#71):**
  - inputs, output and compute are float32. Lower-precision dtypes are rejected statically;
  - the tolerance is |y − ref| ≤ 1e-2 + 1e-2·|ref| against a float64 reference. It is set by
    ScalarE rsqrt's rated 40000 ULP;
  - checked at (8192, 4096) with two seeds, and at (1000, 4096), which is not a multiple of 128.
- **Failures:** a compile error or a wrong answer is a candidate failure. A runtime, bar or
  timer failure is `evaluator_failed`, which is never archived as a score.

## Timing routes

`smoke` picks one route per box and keeps it in `$OE_HOME/timer.json`, so a run never mixes them:
1. **nrtpy** (preferred). Kernels are launched from NumPy and timed in nrtpy `mode="device"`
   (device trace timestamps). The DLAMI venv has no nrtpy, so `make_tarball.py` downloads AWS's
   `nrtpy-2.35.33` cp312 wheel from pip.repos.neuron.amazonaws.com into the tarball. That version
   ships with SDK 2.33.1's runtime-lib 2.35.33. The wheel is under the AWS Neuron Software
   License, which is non-transferable, so it is never committed here. `setup` unpacks it into the
   private venv only.
2. **torch** (fallback). Kernels, bar and copy kernel are all launched on `device="neuron"` tensors.
   Each is timed by host wall clock over 30 launches, then `torch.neuron.synchronize()`. Launch
   overhead is included in all three.

## Guard

`runner/guard.py` runs on the Mac (stage 1) and again on the host before a candidate is executed.
- **Imports:** `nki`, `nki.language`, `nki.isa` and `math` only.
- **Refused outright:** classes, other decorators, names and attributes beginning with `_`,
  `open`/`exec`/`eval`/`getattr`/..., system module names, strings containing `__`,
  lower-precision dtypes, and `nl.shared_constant`.
- **Host-side extra check:** every `nl.*`/`nisa.*` attribute must be in the module's `__all__`
  and not itself a module.
- **A refusal on the host is `evaluator_failed`.** The Mac-side check should have caught it, so
  it means a bypass, never a score.
- **No AWS credentials:** the worker runs with no `AWS_*` variables in its environment.

## The shared box

The runner enforces the box's rules itself:
- **Locks:** `flock -s -o ~/chip.lock flock -o ~/core<k>.lock taskset -c <k+2>,<k+8>` around every
  device run, with `NEURON_RT_VISIBLE_CORES=<k>`. `--exclusive-chip` is only for a granted
  whole-chip slice;
- **Yielding:** nothing starts while `~/chip.want_x` exists;
- **One at a time:** one device process, so at most one compile;
- **Caps:** 19 min per candidate, and a stop before `--until` or the box's hard stop;
- **Kills:** only by its own process group;
- **Files:** a private venv layered on the read-only DLAMI venv with a `.pth`, and private
  TMPDIR and NEFF cache under `/home/ubuntu/agent-oe/`.

## Checked before the window (no trn2)

On an x86_64 Linux host with nki 0.7.0 and neuronx-cc 2.28.7631, installed from
pip.repos.neuron.amazonaws.com:
- `nki.simulate` at LNC=1 and LNC=2, at shapes (256, 512) and (300, 512):
  - the initial program and the smoke kernel are correct;
  - the planted bad kernel is wrong;
  - the copy kernel reproduces x exactly;
  - at LNC=2, `nl.num_programs(0)` is 2.
- neuronx-cc compiles all four kernels for trn2 at (8192, 4096) and (1000, 4096), producing
  `kernel.neff`, in about 3 s each.

Not checkable without a Neuron device: nrtpy timing, the `torch.compile` bar and its NEFF
selection. `probe` and `smoke` exist to check those on the box first.
