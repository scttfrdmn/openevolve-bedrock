# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Phase 2b of the study: score each pair as preregistered on #101 (margin 0.05 of the bound,
Welch 95% CI on held-out q = score / U; 5 seeds for a pair whose 3-seed interval straddled the
margin), against the frozen call.

    python analyze_phase2b.py DATA_DIR --bound 8.2285 --pair haiku:compare_all:WIN --pair sonnet:compare:none

DATA_DIR holds compare*/remeasure.json and the runs' ledgers; writes DATA_DIR/analysis/phase2b_analysis.json.
"""
import argparse
import glob
import json
from pathlib import Path

from openevolve_bedrock import ledger as L
from openevolve_bedrock.remeasure import welch

M = 0.05


def outcome(d, ci):
    if ci is None:
        return "INCONCLUSIVE"
    if ci[0] > 0 and d >= M:
        return "WIN"
    if -M <= ci[0] and ci[1] <= M:
        return "TIE"
    return "INCONCLUSIVE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--bound", type=float, required=True)
    ap.add_argument("--pair", action="append", required=True, help="model:compare_dir:call (call WIN, TIE or none)")
    ap.add_argument("--pricing")
    a = ap.parse_args()
    D, U, rows = Path(a.data), a.bound, []
    for spec in a.pair:
        model, rmdir, call = spec.split(":")
        rm = json.load(open(D / rmdir / "remeasure.json"))
        q = {arm: [(p["mean"] or 0.0) / U for p in rm["programs"].values() if p.get("arm") == arm]   # rejected: q = 0
             for arm in (f"evo_{model}", f"bon_{model}")}
        rejected = {arm: sum(1 for p in rm["programs"].values() if p.get("arm") == arm and p["mean"] is None) for arm in q}
        d, ci = welch(q[f"evo_{model}"], q[f"bon_{model}"])
        rows.append({"model": model, "source": rmdir, "seeds": len(q[f"evo_{model}"]), "q_evo": q[f"evo_{model}"],
                     "q_bon": q[f"bon_{model}"], "A_c": d, "ci95": ci, "outcome": outcome(d, ci), "call": call,
                     "correct": (call == outcome(d, ci)) if call in ("WIN", "TIE") and outcome(d, ci) != "INCONCLUSIVE" else None,
                     "straddles": ci is not None and (ci[0] < -M < ci[1] or ci[0] < M < ci[1]), "rejected": rejected})
    out = {"bound": U, "rows": rows}
    if a.pricing:
        pr = L.load_pricing(Path(a.pricing))
        usd = lambda pat: round(sum(L.summarize([r for r in L.read(Path(f)) if not r.get("kind")], pr).total_usd  # noqa: E731
                                    for f in glob.glob(str(D / pat), recursive=True)), 2)
        out["spend_usd"] = {"screen": usd("screen/**/ledger.jsonl"), "compare": usd("compare/*/s*/ledger.jsonl"),
                            "compare_extra": usd("compare_extra/*/s*/ledger.jsonl")}
    (D / "analysis").mkdir(exist_ok=True)
    json.dump(out, open(D / "analysis" / "phase2b_analysis.json", "w"), indent=1)
    for r in rows:
        ci = r["ci95"]
        print(f"{r['model']:6} n={r['seeds']} ({r['source']}) q_evo {sum(r['q_evo']) / len(r['q_evo']):.3f} "
              f"q_bon {sum(r['q_bon']) / len(r['q_bon']):.3f} A_c {r['A_c']:+.4f} "
              f"CI {'[%+.4f, %+.4f]' % tuple(ci) if ci else '-'} -> {r['outcome']}{' straddles' if r['straddles'] else ''}; "
              f"call {r['call']}{'' if r['correct'] is None else (' (correct)' if r['correct'] else ' (WRONG)')}")
    if "spend_usd" in out:
        print(out["spend_usd"])


if __name__ == "__main__":
    main()
