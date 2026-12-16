# 11-D kissing configuration (#97)

The program defines `construct(seed)` and returns integer vectors C ⊂ Z¹¹. C is valid when
0 ∉ C and |x − y|² ≥ max over z of |z|² for every pair x ≠ y. Then the spheres centred at
2x/|x| kiss the unit sphere: for |x| ≤ |y|, |x − y|² ≥ |y|² gives cos θ ≤ |x|/2|y| ≤ 1/2.
AlphaEvolve's 593 (2025) used this lemma.

- **Score:** |C| / 593, the mean over seeds 0 and 1. A set with any violation scores 0 for
  that seed. 593 is the best-known value, so U = 1 is an achieved bound (#129). More than 868
  vectors (the upper bound) is rejected without a check.
- **Check:** exact, in Python integers; 0.3 s at 868 vectors. Coordinates must be ints
  (not bool or float) with |c| ≤ 2³¹.
- **Isolation:** the candidate runs in its own process per seed, with 20 s of CPU time
  (`KISSING_EVAL_TIME_S`). On timeout the worker exits outright, so a candidate's `except`
  can't swallow it. The static guard allows only the standard library's computation modules.
- **Held-out:** `evaluate_heldout(seed)` uses seeds 1000·(seed+1) and 1000·(seed+1)+1. A
  candidate that is valid only at seeds 0 and 1 passes training and fails here.
- **Initial program:** the cross-polytope ±eᵢ, 22 vectors, q 0.037.
- **Self-test:** `selftest/` has 12 planted defects (including a spin that swallows
  exceptions, and a lazy generator) and the D₁₁ roots as reference (220, q 0.371). 0% false
  accepts.

```bash
oe-bedrock run examples/kissing/initial_program.py examples/kissing/evaluator.py \
    --config examples/kissing/config.yaml
```
