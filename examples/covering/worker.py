# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Runs a candidate's construct(seed) in its own process (#153; as examples/kissing).

    python worker.py CANDIDATE.py OUT.json TIME_LIMIT_S SEED

Writes {"blocks": [...], "s": cpu_seconds} or {"error": str}. The limit is CPU time (ITIMER_PROF,
the clock time.process_time() reads), so load from other processes doesn't change it. The parent
checks the covering.
"""
import importlib.util
import json
import os
import signal
import sys
import time


def main():
    cand, out, limit, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])

    def _alarm(*_):          # exit outright: a candidate's `except` can't swallow this
        with open(out, "w") as f:
            json.dump({"error": f"over the {limit:g} s CPU limit"}, f)
        os._exit(0)

    signal.signal(signal.SIGPROF, _alarm)
    t0 = time.process_time()
    signal.setitimer(signal.ITIMER_PROF, limit)       # module load counts against the limit too
    try:
        spec = importlib.util.spec_from_file_location("candidate", cand)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        blocks = [list(b) for b in mod.construct(seed)]  # inside the limit: a generator runs here
        signal.setitimer(signal.ITIMER_PROF, 0)
        res = {"blocks": blocks, "s": round(time.process_time() - t0, 3)}
        text = json.dumps(res)
    except Exception as e:  # noqa: BLE001
        signal.setitimer(signal.ITIMER_PROF, 0)
        text = json.dumps({"error": f"{type(e).__name__}: {e}"[:300]})
    with open(out, "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
