# Symbolic regression on a hidden formula (#153)

Study phase 4. The program defines `f(x1, x2, x3)`. The data come from one closed-form formula,
generated from a seed by `problem.py`, so no published answer exists.

- **Problem:** the first generator seed from 0 that passes the frozen filters in
  `problem.accept`:
  - the formula uses all three variables;
  - every term carries at least 5% of the variance;
  - |y| ≤ 1e4 on the evaluation box;
  - a quadratic least-squares fit to the shown data scores under 0.5.

  That is seed 15. Its formula is a sum of three terms, and the model never sees it.
- **Shown data:** 64 noiseless points from [1, 3]³, printed in the prompt.
- **Score:** max(0, 1 − NMSE) at 2000 points per seed, drawn uniformly from the wider box
  [0.5, 4]³ (about 81% of its volume lies outside the shown range). The reported score is the mean
  over seeds 0 and 1.
  - The generating formula scores 1.0, so U = 1 is achieved (#129).
  - A constant scores 0.
  - So does any non-finite or non-real value at any point.
- **Held-out:** `evaluate_heldout(seed)` uses evaluation seeds 1000·(seed+1) and 1000·(seed+1)+1,
  which are fresh points from the same box.
- **Isolation:** the candidate runs in its own process per seed, with 10 s of CPU time
  (`SYMREG_EVAL_TIME_S`). The static guard is the kissing example's: standard-library computation
  modules only, no I/O, no dunder attributes.
- **Host:** `SYMREG_HOST=HOST` runs the worker on HOST over ssh, under the host's `python3 -I`.
  The CPU limit applies there. Unset, it runs locally. The study's phase-4 runs use
  `SYMREG_HOST=janus.local`, with the LLM loop on the Mac.
- **Initial program:** the quadratic least-squares fit, q 0.379 (held-out 0.371).
- **Self-test:** `selftest/` holds the generating formula as reference (1.0), 2 nulls and 11
  planted defects. 0% false accepts.
- **Generated files:** `make_files.py` writes the configs, the initial program and the reference
  from `problem.py`, and a test checks that they match.

```bash
oe-bedrock run examples/symreg/initial_program.py examples/symreg/evaluator.py \
    --config examples/symreg/config.yaml
```
