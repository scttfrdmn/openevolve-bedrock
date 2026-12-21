# Max-cut heuristic on sparse spin-glass graphs (#153)

Study phase 4. The program defines `solve(n, edges, seed)` and returns each vertex's side.

- **Instances:** each evaluation seed gives 3 graphs from `problem.py`. They are random simple
  3-regular graphs on 400 vertices (600 edges) with weights +1 or −1, seeded, so they are new
  for every seed.
- **Score:** the mean over 6 graphs (seeds 0 and 1, 3 graphs each) of max(0, cut / best-known
  cut).
  - With signed weights a random cut is worth about 0. All-zeros cuts nothing.
  - A cut above the best-known scores above 1.
- **Best-known cuts:** `best_known.json` stores a best-known cut and its assignment for every
  training and held-out graph (seeds 0, 1, 1000, 1001, …, 4000, 4001). Each is the best of a
  CP-SAT run (120 s, 8 workers, hinted) and simulated annealing (4000 sweeps × 4 restarts),
  from `make_best_known.py`, which needs `ortools` (not a dependency). The tests recompute every
  stored cut, so U = 1 is achieved (#129). CP-SAT's upper bound is stored beside each one.
- **Limits:** each `solve` call has 2.5 s of CPU time (`MAXCUT_CALL_TIME_S`), and so does module
  load. The prompt asks for 2 s, which leaves a margin. The alarm exits the worker outright. The
  static guard is the kissing example's, and it also rejects `time.sleep`. The score depends on
  how much search fits in 2 s, so it depends a little on the host's CPU. The host is recorded.
- **Host:** `MAXCUT_HOST=HOST` runs the worker on HOST over ssh, under the host's `python3 -I`.
  The CPU limit applies there. Unset, it runs locally. The study's phase-4 runs use
  `MAXCUT_HOST=janus.local`, with the LLM loop on the Mac.
- **Held-out:** `evaluate_heldout(seed)` uses the graphs of seeds 1000·(seed+1) and
  1000·(seed+1)+1.
- **Initial program:** one greedy pass, q 0.710 (held-out 0.699–0.712). A plain 1 s annealer
  scores 0.953 (held-out 0.950), so the bound is reachable with standard search.
- **Self-test:** 1 null (all zeros) and 10 planted defects. 0% false accepts. The initial program
  is the reference.

```bash
oe-bedrock run examples/maxcut/initial_program.py examples/maxcut/evaluator.py \
    --config examples/maxcut/config.yaml
```
