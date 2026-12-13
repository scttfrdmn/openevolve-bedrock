# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Phase 2a analysis, as preregistered on #101 (2026-12-08) and its analysis details (2026-12-11)."""
import json, sys, statistics as S
from pathlib import Path

sys.path.insert(0, "/Users/scttfrdmn/src/openevolve-bedrock/src")
from openevolve_bedrock.remeasure import welch  # noqa: E402

ROOT = Path.home() / ".xtmp/study/phase2"
CALLS = json.load(open("/Users/scttfrdmn/src/openevolve-bedrock/experiments/study/phase1_calls.json"))["problems"]
CALIB = {"level2_12_Gemm_Multiply_LeakyReLU", "level2_50_ConvTranspose3d_Scaling_AvgPool_BiasAdd_Scaling"}
MARGIN = 0.05


def outcome(d, ci):
    if ci is None:
        return "INCONCLUSIVE"
    if ci[0] > 0 and d >= MARGIN:
        return "WIN"
    if -MARGIN <= ci[0] and ci[1] <= MARGIN:
        return "TIE"
    return "INCONCLUSIVE"


def cls(call):
    return "WIN" if call.startswith("WIN") else ("TIE" if call.startswith("TIE") else None)


STRADDLE = set(json.load(open(Path.home() / ".xtmp/study/phase2a_analysis_3seeds.json"))["straddling_pairs"])
rows = []
for prob, c in sorted(CALLS.items()):
    rm3 = json.load(open(ROOT / prob / "compare" / "remeasure.json"))
    rm5p = ROOT / prob / "compare_all" / "remeasure.json"
    rm5 = json.load(open(rm5p)) if rm5p.exists() else None
    U = c["U"]
    for model in ("sonnet", "haiku"):
        five = f"{prob}:{model}" in STRADDLE            # pre-specified: 5 seeds for straddling pairs only
        rm = rm5 if five else rm3
        q = {}
        rejected = {}
        for arm in (f"evo_{model}", f"bon_{model}"):
            vals, rej = [], 0
            for name, p in rm["programs"].items():
                if p.get("arm") == arm:
                    if p["mean"] is None:
                        rej += 1
                        vals.append(0.0)              # failed held-out correctness: q = 0 (#101 detail 1)
                    else:
                        vals.append(p["mean"] / U)
            q[arm], rejected[arm] = vals, rej
        d, ci = welch(q[f"evo_{model}"], q[f"bon_{model}"])
        out = outcome(d, ci)
        straddle = ci is not None and (ci[0] < -MARGIN < ci[1] or ci[0] < MARGIN < ci[1])
        call = c["models"][model]["call"]
        rows.append({"problem": prob, "model": model, "calibration": prob in CALIB, "call": call, "pred": cls(call),
                     "q_evo": q[f"evo_{model}"], "q_bon": q[f"bon_{model}"], "A_c": d, "ci95": ci, "outcome": out,
                     "straddles_margin": straddle, "rejected": rejected, "q_max_screen": c["models"][model]["q_max"],
                     "seeds": len(q[f"evo_{model}"]), "extended": five})

val = [r for r in rows if not r["calibration"]]
scored = [r for r in val if r["pred"] and r["outcome"] in ("WIN", "TIE")]
acc = sum(r["pred"] == r["outcome"] for r in scored) / len(scored) if scored else None
outs = [r["outcome"] for r in val if r["outcome"] in ("WIN", "TIE")]
majority = max(set(outs), key=outs.count) if outs else None
maj_acc = sum(majority == r["outcome"] for r in scored) / len(scored) if scored else None
head_acc = sum(("WIN" if r["q_max_screen"] <= 0.7 else "TIE") == r["outcome"] for r in scored) / len(scored) if scored else None
refute_a = sum(1 for r in val if r["pred"] == "TIE" and r["outcome"] == "WIN")
refute_b = sum(1 for r in val if r["call"] == "WIN-compounding" and r["outcome"] == "TIE")
summary = {"rows": rows, "H4": {"scored_pairs": len(scored), "accuracy": acc, "majority_class": majority,
                                "majority_accuracy": maj_acc, "headroom_only_accuracy": head_acc,
                                "coverage_no_call": sum(1 for r in val if not r["pred"]),
                                "outcome_inconclusive": sum(1 for r in val if r["outcome"] == "INCONCLUSIVE")},
           "refutation": {"a_called_TIE_came_WIN": refute_a, "b_called_WINcomp_came_TIE": refute_b,
                          "e_not_above_both_baselines": (acc is not None and (acc <= (maj_acc or 0) or acc <= (head_acc or 0)))},
           "straddling_pairs": [f"{r['problem']}:{r['model']}" for r in rows if r["straddles_margin"]]}
json.dump(summary, open(Path.home() / ".xtmp/study/phase2a_analysis_final.json", "w"), indent=1, default=str)
f = lambda v: "—" if v is None else f"{v:+.3f}"
for r in rows:
    ci = r["ci95"]
    print(f"{'C' if r['calibration'] else ' '} {r['problem'][:40]:40} {r['model']:6} call {r['call']:16} "
          f"q_evo {S.mean(r['q_evo']):.3f} q_bon {S.mean(r['q_bon']):.3f} A_c {f(r['A_c'])} "
          f"CI {('[%+.3f, %+.3f]' % tuple(ci)) if ci else '—':18} -> {r['outcome']:12}{' straddles' if r['straddles_margin'] else ''}"
          f"{' rej ' + str(r['rejected']) if any(r['rejected'].values()) else ''} n={r['seeds']}")
print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1, default=str))
