# Examples

In `function_minimization/` and `circle_packing/`, `initial_program.py` and
`evaluator.py` are copied verbatim from [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve)
(Apache License 2.0, Copyright Asankhaya Sharma), as is
`circle_packing/requirements.txt`. Only their `config.yaml` files are new: they
point the same problems at Amazon Bedrock. `kissat/` is this project's own; its
`initial_program.c` is Kissat's `src/restart.c` (MIT, see `kissat/LICENSE.kissat`).
`qiskit_routing/` is this project's own; its circuits are downloaded from
Benchpress (Apache-2.0) by `prepare.py`, not committed. `kernelbench/` is this
project's own; KernelBench's problems and static checker (MIT) are downloaded
by its `prepare.py`, not committed. `stencil/` and `multigrid/` are this project's own;
`multigrid/`'s bound image downloads hypre (Apache-2.0 or MIT) at build time.

| directory | what it is | why it is here |
|---|---|---|
| `function_minimization/` | 10-iteration toy problem | cheapest end-to-end check of credentials, model access and the ledger |
| `circle_packing/` | n=26 circle packing, the AlphaEvolve paper's Figure 14 problem | the standard reference point: AlphaEvolve 2.635, OpenEvolve 2.634 |
| `kissat/` | Kissat SAT solver restart policy, PAR-2 on 24 SAT Competition instances | evaluator-heavy: one evaluation is up to 24 × 300 s of solver time ([README](kissat/README.md)) |
| `qiskit_routing/` | Qiskit transpiler pipeline for IBM Torino, CZ count vs preset level 2 on Benchpress circuits | low-noise CPU problem with a compute-matched bar; evaluates locally in ~10 s ([README](qiskit_routing/README.md)) |
| `kernelbench/` | a CUDA/Triton kernel for one KernelBench problem, vs the best of PyTorch eager and `torch.compile` | GPU problem: correctness and reward-hack checks, evaluated on a GPU host over SSH, ~1 min ([README](kernelbench/README.md)) |
| `stencil/` | 8 sweeps of a 27-point stencil on a 256³ float64 grid in C with OpenMP, vs the naive one-sweep-at-a-time version | CPU problem with a measured bound (U ≈ 14) where temporal blocking is the lever; evaluated in a container on an x86_64 host over SSH, ~4 s ([README](stencil/README.md)) |
| `multigrid/` | a C solver for −∇·(a∇u) = f on a 255³ grid (variable coefficients, residual 1e-8) with OpenMP, vs a textbook V-cycle | CPU problem whose bound is an expert library (hypre) timed on the same host, which here is slower than the bar (U ≈ 0.94; loose ceiling U ≈ 12.7); evaluated in a container on an x86_64 host over SSH, ~46 s ([README](multigrid/README.md)) |

Candidate programs run in the same interpreter as the evaluator. Upstream's
best circle packing (2.63598) uses `scipy.optimize.minimize`; without scipy
installed every such candidate scores 0, which caps the run.

Before the first run:

```bash
pip install -r circle_packing/requirements.txt                        # scipy, matplotlib
cp ../src/openevolve_bedrock/pricing.example.yaml ../pricing.yaml   # fill in prices
oe-bedrock models --profiles --vendor anthropic                       # confirm model ids
oe-bedrock check --config circle_packing/config.yaml                  # one call per model
```
