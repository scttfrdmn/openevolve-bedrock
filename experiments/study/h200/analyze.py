# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""#147: recompute each phase-2a pair's A_c and outcome from the H200 re-measures, with U
recomputed on the H200 by the phase-2a definition (U = max(bar_ms / bound_ms, 1)), and the same
seed set per pair as phase 2a (5 seeds for the straddling pairs, else 3)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".xtmp/study/snap20/src"))
from openevolve_bedrock.remeasure import welch  # noqa: E402

S = Path.home() / ".xtmp/study"
D = Path(sys.argv[1]) if len(sys.argv) > 1 else S / "h200"
MARGIN = 0.05
CALLS = json.load(open(S / "snap20/experiments/study/phase1_calls.json"))["problems"]
P2A = {(r["problem"], r["model"]): r for r in json.load(open(S / "phase2a_analysis_final.json"))["rows"]}


def outcome(d, ci):
    if ci is None:
        return "INCONCLUSIVE"
    if ci[0] > 0 and d >= MARGIN:
        return "WIN"
    if -MARGIN <= ci[0] and ci[1] <= MARGIN:
        return "TIE"
    return "INCONCLUSIVE"


def last(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    return [r for r in rows if "problem" in r][-1]


rows = []
for rm_path in sorted(D.glob("*/remeasure.json")):
    prob = rm_path.parent.name
    bar, roof = last(D / "out" / f"bar_{prob}.jsonl"), last(D / "out" / f"roofline_{prob}.jsonl")
    U = max(bar["bar_ms"] / roof["bound_ms"], 1.0)
    rm = json.load(open(rm_path))
    for model in ("sonnet", "haiku"):
        ref = P2A[(prob, model)]
        q, rej = {}, {}
        for arm in (f"evo_{model}", f"bon_{model}"):
            seeds = range(ref["seeds"])
            progs = [rm["programs"].get(f"{arm}/s{s}") for s in seeds]
            q[arm] = [0.0 if p is None or p["mean"] is None else p["mean"] / U for p in progs]
            rej[arm] = sum(1 for p in progs if p is None or p["mean"] is None)
        d, ci = welch(q[f"evo_{model}"], q[f"bon_{model}"])
        rows.append({"problem": prob, "model": model, "U_h200": U, "U_5090": CALLS[prob]["U"], "seeds": ref["seeds"],
                     "A_c": d, "ci95": ci, "outcome": outcome(d, ci), "outcome_5090": ref["outcome"],
                     "A_c_5090": ref["A_c"], "rejected": rej, "q": q})
wins = [r for r in rows if r["outcome_5090"] == "WIN"]
ties = [r for r in rows if r["outcome_5090"] == "TIE"]
summary = {"problems": len({r["problem"] for r in rows}), "rows": rows,
           "wins_held": sum(r["outcome"] == "WIN" for r in wins), "wins_measured": len(wins),
           "ties_held": sum(r["outcome"] == "TIE" for r in ties), "ties_measured": len(ties),
           "rejected_programs": sum(sum(r["rejected"].values()) for r in rows)}
json.dump(summary, open(D / "analysis.json", "w"), indent=1)
for r in rows:
    ci = r["ci95"]
    print(f"{r['problem'][:34]:34} {r['model']:6} U {r['U_h200']:.3f}  A_c {r['A_c']:+.3f} "
          f"({ci[0]:+.3f}..{ci[1]:+.3f})  {r['outcome']:12} 5090: {r['outcome_5090']:12} {r['A_c_5090']:+.3f}  rej {r['rejected']}")
print(f"WINs held {summary['wins_held']}/{summary['wins_measured']}, TIEs held {summary['ties_held']}/{summary['ties_measured']}, "
      f"rejected programs {summary['rejected_programs']}")
