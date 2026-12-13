# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Run-validity audit (#101 data-quality rule): a run is valid only if >= 90% of its LLM calls succeeded
and >= 90% of its candidate evaluations completed (not skipped as evaluator_failed)."""
import json, glob, re, sys
from pathlib import Path
root = Path(sys.argv[1])
bad = []
for run in sorted(root.glob("*/compare/*/s*")):
    arm = run.parent.name
    if not (run / "run" / "best" / "best_program_info.json").exists():
        continue
    llm_fail = 0
    for f in glob.glob(str(run / "run" / "logs" / "*.log")):
        llm_fail += sum(1 for l in open(f, errors="ignore") if "LLM generation failed" in l)
    calls = sum(1 for l in open(run / "ledger.jsonl") if l.strip() and '"kind"' not in l) if (run / "ledger.jsonl").exists() else 0
    skipped = 0
    if (run / "run" / "samples.jsonl").exists():
        xs = [json.loads(l) for l in open(run / "run" / "samples.jsonl")]
        skipped = sum(1 for x in xs if "EvaluationSkipped" in str(x.get("error", "")))
        llm_fail += sum(1 for x in xs if re.search(r"connect|Endpoint|EndpointConnectionError", str(x.get("error", "")), re.I))
        n_eval = len(xs)
    else:
        recs = [json.loads(l) for l in open(run / "ledger.jsonl") if '"kind":"outcome"' in l.replace(" ", "")]
        last = {}
        for r in recs:
            last[r.get("program_id")] = r["class"]
        skipped = sum(1 for c in last.values() if c == "evaluator_failed")
        n_eval = max(1, len(last))
    budget = 50
    ok = llm_fail <= 0.10 * budget and skipped <= 0.10 * max(n_eval, 1)
    if not ok:
        bad.append(str(run))
    print(f"{'OK ' if ok else 'BAD'} {str(run.relative_to(root))[:70]:70} llm_fail {llm_fail:3d} calls {calls:3d} skipped {skipped:3d}/{n_eval}")
print("INVALID:", len(bad))
Path(sys.argv[2]).write_text("\n".join(bad) + ("\n" if bad else ""))
