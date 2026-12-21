# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Runs a candidate's solve(n, edges, seed) on one evaluation seed's instances (#153).

    python worker.py CANDIDATE.py INSTANCES.json OUT.json CALL_LIMIT_S SEED

Writes {"cuts": [[0/1, ...], ...], "s": [cpu seconds per call]} or {"error": str}. Module load
gets CALL_LIMIT_S of CPU time, and so does each call (ITIMER_PROF). The alarm exits outright so a
candidate's `except` can't swallow it. Each call gets its own copy of the edge list. The parent
checks and scores the assignments against its own copy.
"""
import importlib.util
import json
import os
import signal
import sys
import time


def main():
    cand, inst, out, limit, seed = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
    graphs = json.load(open(inst))
    where = ["module load"]

    def _alarm(*_):
        with open(out, "w") as f:
            json.dump({"error": f"{where[0]}: over the {limit:g} s CPU limit"}, f)
        os._exit(0)

    signal.signal(signal.SIGPROF, _alarm)
    try:
        signal.setitimer(signal.ITIMER_PROF, limit)
        spec = importlib.util.spec_from_file_location("candidate", cand)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        signal.setitimer(signal.ITIMER_PROF, 0)
        cuts, secs = [], []
        for k, (n, edges) in enumerate(graphs):
            where[0] = f"graph {k}"
            t0 = time.process_time()
            signal.setitimer(signal.ITIMER_PROF, limit)
            x = list(mod.solve(n, [tuple(e) for e in edges], seed))   # a generator runs inside the limit
            signal.setitimer(signal.ITIMER_PROF, 0)
            secs.append(round(time.process_time() - t0, 3))
            if len(x) != n or any(type(b) not in (int, bool) or b not in (0, 1) for b in x):
                raise ValueError(f"graph {k}: solve must return a list of {n} values, each 0 or 1")
            cuts.append([int(b) for b in x])
        text = json.dumps({"cuts": cuts, "s": secs})
    except Exception as e:  # noqa: BLE001
        signal.setitimer(signal.ITIMER_PROF, 0)
        text = json.dumps({"error": f"{type(e).__name__}: {e}"[:300]})
    with open(out, "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
