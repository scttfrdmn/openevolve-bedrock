# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Pre-specified +2 seeds (#101) for pairs whose A_c interval straddles ±0.05: seeds 3-4, both arms of
that model, on the screening host. Then one fresh remeasure over all 5 seeds of every affected problem.

    KB_HOST=<host> python run_extra_seeds.py PHASE2_DIR analysis.json
"""
import json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KB = ROOT / "examples" / "kernelbench"
CALLS = json.loads((Path(__file__).parent / "phase1_calls.json").read_text())["problems"]


def main(phase2, analysis):
    host = os.environ["KB_HOST"]
    pairs = [p.split(":") for p in json.loads(Path(analysis).read_text())["straddling_pairs"]]
    by_prob = {}
    for prob, model in pairs:
        if host.startswith(CALLS[prob]["host"]):
            by_prob.setdefault(prob, []).append(model)
    for prob, models in by_prob.items():
        d = Path(phase2) / prob
        level, name = prob.split("_", 1)
        env = {**os.environ, "KB_PROBLEM": f"{level}/{name}"}
        subprocess.run([sys.executable, str(KB / "prepare.py")], env=env, check=True, capture_output=True)
        base = (d / "arms.yaml").read_text()
        head, arms = base.split("arms:\n")
        keep = [l for l in arms.splitlines() if any(l.strip().startswith(f"{a}_{m}:") for m in models for a in ("evo", "bon"))]
        extra = head.replace("seeds: [0, 1, 2]", "seeds: [3, 4]") + "arms:\n" + "\n".join(keep) + "\n"
        (d / "arms_extra.yaml").write_text(extra)
        if not (d / "compare_extra" / "results.json").exists():
            print(prob, models, "extra seeds", flush=True)
            p = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "compare", str(d / "arms_extra.yaml"),
                                "--out", str(d / "compare_extra")], capture_output=True, text=True, env=env)
            (d / "compare_extra.log").write_text(p.stdout + p.stderr)
            print(prob, "extra exit", p.returncode, flush=True)
            if p.returncode:
                continue
        # one fresh remeasure over all 5 seeds: a merged view of both compare dirs
        allv = d / "compare_all"
        if not (allv / "remeasure.json").exists():
            allv.mkdir(exist_ok=True)
            r0 = json.loads((d / "compare" / "results.json").read_text())
            r1 = json.loads((d / "compare_extra" / "results.json").read_text())
            for src, res in (("compare", r0), ("compare_extra", r1)):
                for run in res["runs"]:
                    link = allv / run["arm"] / f"s{run['seed']}"
                    link.parent.mkdir(parents=True, exist_ok=True)
                    if not link.exists():
                        link.symlink_to(d / src / run["arm"] / f"s{run['seed']}")
            (allv / "results.json").write_text(json.dumps({**r0, "runs": r0["runs"] + r1["runs"]}))
            print(prob, "remeasure all seeds", flush=True)
            p = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "remeasure", str(allv), "--seeds", "0,1,2,3"],
                               capture_output=True, text=True, env=env)
            (d / "remeasure_all.log").write_text(p.stdout + p.stderr)
            print(prob, "remeasure exit", p.returncode, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
