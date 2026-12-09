# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Phase 2a of the study (#92): per KernelBench problem, on the host that screened it.

    KB_HOST=<host> python experiments/study/run_phase2.py OUT_DIR --only PROBLEM ...

Per problem, one `oe-bedrock compare`:
- four arms: evolution and best-of-N, each with Sonnet 5.5 alone and Haiku 5.5 alone;
- seeds 0-2, 50 LLM calls each, budget prefixes at 5, 10 and 50 calls;
- hit at the screen's hit score (hit_q × U).

Then `oe-bedrock remeasure` scores every winner and the initial program fresh, at held-out seeds 0-3.
Resumable: compare skips finished runs; remeasure runs once.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KB = ROOT / "examples" / "kernelbench"
CALLS = json.loads((Path(__file__).parent / "phase1_calls.json").read_text())["problems"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--only", nargs="+", required=True)
    ap.add_argument("--pricing", default=str(ROOT / "pricing.yaml"))
    a = ap.parse_args()
    host = os.environ["KB_HOST"]
    for prob in a.only:
        c = CALLS[prob]
        assert host.startswith(c["host"]), f"{prob} was screened on {c['host']}, not {host}"
        level, name = prob.split("_", 1)
        kb = f"{level}/{name}"
        d = Path(a.out) / prob
        d.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "KB_PROBLEM": kb}
        subprocess.run([sys.executable, str(KB / "prepare.py")], env=env, check=True, capture_output=True)
        hit = c["models"]["sonnet"]["hit_q"] * c["U"]
        (d / "arms.yaml").write_text(f"""initial: {KB / '.cache' / 'programs' / (prob + '.py')}
evaluator: {KB / 'evaluator.py'}
config: {KB / 'config_sonnet.yaml'}
iterations: 50
seeds: [0, 1, 2]
pricing: {a.pricing}
budgets: [5, 10, 50]
hit: {hit}
env: {{KB_PROBLEM: {kb}, KB_HOST: {host}, AWS_PROFILE: aws, AWS_REGION: us-west-2, OE_BEDROCK_FITNESS_INTEGRITY: "1"}}
arms:
  evo_sonnet: {{config: {KB / 'config_sonnet.yaml'}}}
  bon_sonnet: {{kind: bestofn, config: {KB / 'config_sonnet.yaml'}}}
  evo_haiku: {{config: {KB / 'config_haiku.yaml'}}}
  bon_haiku: {{kind: bestofn, config: {KB / 'config_haiku.yaml'}}}
""")
        if not (d / "compare" / "results.json").exists():
            print(prob, "compare", flush=True)
            p = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "compare", str(d / "arms.yaml"),
                                "--out", str(d / "compare")], capture_output=True, text=True, env=env)
            (d / "compare.log").write_text(p.stdout + p.stderr)
            print(prob, "compare exit", p.returncode, flush=True)
            if p.returncode:
                continue
        if not (d / "compare" / "remeasure.json").exists():
            print(prob, "remeasure", flush=True)
            p = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "remeasure", str(d / "compare"),
                                "--seeds", "0,1,2,3"], capture_output=True, text=True, env=env)
            (d / "remeasure.log").write_text(p.stdout + p.stderr)
            print(prob, "remeasure exit", p.returncode, flush=True)


if __name__ == "__main__":
    main()
