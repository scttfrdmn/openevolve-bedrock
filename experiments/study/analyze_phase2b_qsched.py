# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Phase 2b, qsched case 2: the pairs scored as preregistered on #101 (margin 0.05, Welch 95% CI on
held-out q; 5 seeds for a pair whose 3-seed interval straddled the margin)."""
import glob, json, sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / ".xtmp/study/snap5/src"))
from openevolve_bedrock.remeasure import welch  # noqa: E402
from openevolve_bedrock import ledger as L  # noqa: E402

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]   # the phase-2b qsched data dir
M = 0.05
CALL = {"sonnet": "TIE-headroom", "haiku": "TIE-headroom"}   # frozen on #101, screen.json sha256 7f49efdc...


def outcome(d, ci):
    if ci is None:
        return "INCONCLUSIVE"
    if ci[0] > 0 and d >= M:
        return "WIN"
    if -M <= ci[0] and ci[1] <= M:
        return "TIE"
    return "INCONCLUSIVE"


rows = []
for model, rmdir in (("sonnet", "compare"), ("haiku", "compare"), ("haiku", "compare_all")):
    rm = json.load(open(D / rmdir / "remeasure.json"))
    q = {a: [p["mean"] if p["mean"] is not None else 0.0 for p in rm["programs"].values() if p.get("arm") == a]
         for a in (f"evo_{model}", f"bon_{model}")}
    d, ci = welch(q[f"evo_{model}"], q[f"bon_{model}"])
    straddle = ci[0] < -M < ci[1] or ci[0] < M < ci[1]
    rows.append({"model": model, "seeds": len(q[f"evo_{model}"]), "q_evo": q[f"evo_{model}"], "q_bon": q[f"bon_{model}"],
                 "A_c": d, "ci95": ci, "outcome": outcome(d, ci), "straddles": straddle, "call": CALL[model],
                 "q_init": rm["programs"]["initial"]["mean"], "source": rmdir})
pr = L.load_pricing(Path.home() / ".xtmp/study/snap5/pricing.yaml")
usd = lambda pat: round(sum(L.summarize([r for r in L.read(Path(f)) if not r.get("kind")], pr).total_usd
                            for f in glob.glob(str(D / pat), recursive=True)), 2)
spend = {"screen": usd("screen/**/ledger.jsonl"), "invalid_screens": usd("screen_invalid_*/**/ledger.jsonl"),
         "compare": usd("compare/*/s*/ledger.jsonl"), "compare_extra": usd("compare_extra/*/s*/ledger.jsonl")}
json.dump({"rows": rows, "spend_usd": spend}, open(D / "analysis" / "phase2b_qsched_analysis.json", "w"), indent=1)
for r in rows:
    print(f"{r['model']:6} n={r['seeds']} ({r['source']}) A_c {r['A_c']:+.4f} CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] "
          f"-> {r['outcome']}{' straddles' if r['straddles'] else ''}; call {r['call']}")
print(spend, "total", round(sum(spend.values()), 2))
