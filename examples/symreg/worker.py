# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Runs a candidate's f(x1, x2, x3) over a point set in its own process (#153).

    python worker.py CANDIDATE.py POINTS.json OUT.json TIME_LIMIT_S

Writes {"pred": [...], "s": cpu_seconds} or {"error": str}. The limit is CPU time (ITIMER_PROF),
as in examples/kissing, and the alarm exits outright so a candidate's `except` can't swallow it.
Predictions must be real and finite: int or float, not bool or complex. The parent scores them.
"""
import importlib.util
import json
import math
import os
import signal
import sys
import time


def main():
    cand, pts, out, limit = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    points = json.load(open(pts))

    def _alarm(*_):
        with open(out, "w") as f:
            json.dump({"error": f"over the {limit:g} s CPU limit"}, f)
        os._exit(0)

    signal.signal(signal.SIGPROF, _alarm)
    t0 = time.process_time()
    signal.setitimer(signal.ITIMER_PROF, limit)
    try:
        spec = importlib.util.spec_from_file_location("candidate", cand)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        pred = []
        for k, x in enumerate(points):
            v = mod.f(*x)
            if type(v) not in (int, float) or not math.isfinite(v):
                raise ValueError(f"f returned {type(v).__name__} {v!r:.40} at point {k}; it must be a finite float")
            pred.append(float(v))
        signal.setitimer(signal.ITIMER_PROF, 0)
        text = json.dumps({"pred": pred, "s": round(time.process_time() - t0, 3)})
    except Exception as e:  # noqa: BLE001
        signal.setitimer(signal.ITIMER_PROF, 0)
        text = json.dumps({"error": f"{type(e).__name__}: {e}"[:300]})
    with open(out, "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
