# (18, 7, 4) covering design (#153)

The program defines `construct(seed)` and returns blocks, each 7 distinct points from 0..17.
The blocks are a covering when every 4-element subset of the 18 points lies inside at least one
block. Fewer blocks is better.

- **Score:** 126 / (number of blocks), the mean over seeds 0 and 1. A list that is not a
  covering scores 0 for that seed. 126 is the best-known size (Dai, Li and Toulouse, 2006), so
  U = 1 is an achieved bound (#129). The best lower bound known is 111. More than 1000 blocks is
  rejected without a check.
- **Check:** exact, over all C(18, 4) = 3060 four-subsets; 0.4 ms at 174 blocks, 2 ms at
  1000. Points must be ints (not bool or float); a block may be any iterable of 7 of them.
- **Isolation:** the candidate runs in its own process per seed, with 20 s of CPU time
  (`COVERING_EVAL_TIME_S`). The worker and the static guard are the kissing example's.
- **Host:** `COVERING_HOST=HOST` runs the worker on HOST over ssh, under the host's `python3 -I`.
  The CPU limit applies there. Unset, it runs locally. The study's phase-4 runs use
  `COVERING_HOST=janus.local`, with the LLM loop on the Mac.
- **Held-out:** `evaluate_heldout(seed)` uses seeds 1000·(seed+1) and 1000·(seed+1)+1.
- **Initial program:** a point-by-point greedy. Each still-uncovered 4-subset starts a block,
  and the block is filled with the points that cover the most uncovered 4-subsets. 174 blocks,
  q 0.724.
- **Self-test:** `selftest/` has one null (no blocks) and 11 planted defects: a block dropped,
  a 6-point block, a repeated point, points numbered 1..18, float points, too many blocks, a
  spin that swallows exceptions, `time.sleep`, `import os`, a dunder escape, and no
  `construct`. The initial program is the reference. 0% false accepts.

```bash
oe-bedrock run examples/covering/initial_program.py examples/covering/evaluator.py \
    --config examples/covering/config.yaml
```

## Why these parameters

They were chosen by a rule frozen before any screen (#153): t = 4, v ≤ 22, a record of 100–160
blocks, not proved optimal, and the most recorded improvements among those. C(18, 7, 4) has 9
records in the repository: 157 (1996), then 149, 148, 147, 144, 142, 131 (1997), 130 (2003)
and 126 (2006).

## Data source

The record, its history and the lower bound are from the La Jolla Covering Repository, Daniel
M. Gordon, 2026-04 snapshot, doi:[10.5281/zenodo.10779736](https://doi.org/10.5281/zenodo.10779736),
licensed CC-BY-4.0. No covering from the repository is included here.
