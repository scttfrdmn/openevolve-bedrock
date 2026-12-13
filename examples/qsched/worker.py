# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Runs a candidate's schedule(instance) on instances, in its own process (issue #109).

    python worker.py CANDIDATE.py OUT.json TIME_LIMIT_S INSTANCE.json.gz ...

Writes {name: {"schedule": {...}, "s": cpu_seconds} | {"error": str}}. Each instance has its own CPU-time
limit (ITIMER_PROF, the clock time.process_time() reads), so load from other processes doesn't change it. The parent checks every schedule with qsched's oracle.
"""
import gzip
import importlib.util
import json
import signal
import sys
import time


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout()


def main():
    cand, out, limit, paths = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4:]
    spec = importlib.util.spec_from_file_location("candidate", cand)
    mod = importlib.util.module_from_spec(spec)
    res = {}
    try:
        spec.loader.exec_module(mod)
        fn = getattr(mod, "schedule")
    except Exception as e:  # noqa: BLE001
        json.dump({"__load__": {"error": f"{type(e).__name__}: {e}"[:500]}}, open(out, "w"))
        return
    signal.signal(signal.SIGPROF, _alarm)
    for p in paths:
        inst = json.loads(gzip.open(p).read())["instance"]
        t0 = time.process_time()
        signal.setitimer(signal.ITIMER_PROF, limit)
        try:
            sched = fn(inst)
            signal.setitimer(signal.ITIMER_PROF, 0)
            res[inst["name"]] = {"schedule": sched, "s": round(time.process_time() - t0, 3)}
        except Timeout:
            res[inst["name"]] = {"error": f"over the {limit:g} s CPU limit"}
        except Exception as e:  # noqa: BLE001
            signal.setitimer(signal.ITIMER_PROF, 0)
            res[inst["name"]] = {"error": f"{type(e).__name__}: {e}"[:300]}
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
