# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Stand-in for eval_worker.py in tests: behaviour chosen by a marker in the candidate."""
import json
import sys
import time

cand, meta, out = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
code = open(cand).read()
if "HANG" in code:
    time.sleep(60)
elif "CRASH" in code:
    sys.exit(3)
else:
    ok = "WRONG" not in code
    json.dump({"correct": ok, "combined_score": 2.5 if ok else 0.0, "problem": meta.get("problem"),
               "candidate_us": 4.0, "bar_us": 10.0, **({} if ok else {"error": "max abs error 0.5"})}, open(out, "w"))
