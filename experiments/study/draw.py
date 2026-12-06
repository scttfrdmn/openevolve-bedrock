# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""The study's KernelBench problem draw (#107, #92).

    python experiments/study/draw.py      # writes experiments/study/draw_result.json

The problems are drawn from the eligible pool, 4 per headroom tertile, with a random generator
seeded by the sha256 of draw.yaml, so the draw is fixed by the committed spec. Every drawn problem is
screened and run whatever the screen predicts. Otherwise the screen is never tested where it says
"don't run".
"""
import csv
import hashlib
import json
import random
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def draw():
    raw = (HERE / "draw.yaml").read_bytes()
    spec = yaml.safe_load(raw)
    seed = hashlib.sha256(raw).hexdigest()
    rows = [r for r in csv.DictReader(open(HERE / spec["pool"])) if r["problem"] not in set(spec["exclude"])]
    rows.sort(key=lambda r: (float(r["headroom"]), r["problem"]))
    n, k = len(rows), int(spec["strata"])
    rng = random.Random(seed)
    picked, strata = [], []
    for i in range(k):
        stratum = rows[i * n // k:(i + 1) * n // k]
        strata.append({"stratum": i, "headroom_range": [float(stratum[0]["headroom"]), float(stratum[-1]["headroom"])],
                       "size": len(stratum)})
        for r in rng.sample(stratum, int(spec["per_stratum"])):
            picked.append({**r, "stratum": i})
    twins = rng.sample([p["problem"] for p in picked], int(spec.get("twins", 0)))
    return {"spec_sha256": seed, "eligible": n, "strata": strata, "problems": picked, "twins": twins}


if __name__ == "__main__":
    out = draw()
    (HERE / "draw_result.json").write_text(json.dumps(out, indent=1))
    for p in out["problems"]:
        print(p["stratum"], p["problem"], p["headroom"], p["bound_kind"])
    print("twins:", out["twins"])
