# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Phase 1 of the study (#92): `oe-bedrock screen` on the calibration cases, then the KernelBench draw.

    KB_HOST=ceres.local python experiments/study/run_screens.py OUT_DIR [--only PROBLEM ...]

Problems run one at a time (one GPU), and each is resumable (`screen` skips finished best-of-N
runs). Per problem: Sonnet 5.5 (30 samples) and Haiku 5.5 (60 samples), a 3 × 5 stepping-stone probe
and 3 + 1 programs × 5 re-evaluations for noise. The bound is U = bar / roofline bound in
score units, floored at 1 where the screen's bound underestimates the bar (bound_kind in the table).
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KB = ROOT / "examples" / "kernelbench"
CALIBRATION = ["level2_12_Gemm_Multiply_LeakyReLU", "level2_50_ConvTranspose3d_Scaling_AvgPool_BiasAdd_Scaling"]


def problems():
    draw = json.loads((Path(__file__).parent / "draw_result.json").read_text())
    return CALIBRATION + [p["problem"] for p in draw["problems"]]


def headroom(path=None):
    """Per-host table: U must come from the bar and bound measured on the GPU that screens the problem."""
    f = Path(path) if path else Path(__file__).parent / "kernelbench_headroom.csv"
    return {r["problem"]: r for r in csv.DictReader(open(f))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--pricing", default=str(ROOT / "pricing.yaml"))
    ap.add_argument("--headroom", help="per-host headroom CSV (default: the RTX 5090's)")
    a = ap.parse_args()
    hr = headroom(a.headroom)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for prob in a.only or problems():
        level, name = prob.split("_", 1)
        kb = f"{level}/{name}"
        d = out / prob
        d.mkdir(exist_ok=True)
        if (d / "screen" / "screen.json").exists():
            print(prob, "done", flush=True)
            continue
        env = {**os.environ, "KB_PROBLEM": kb}
        subprocess.run([sys.executable, str(KB / "prepare.py")], env=env, check=True, capture_output=True)
        row = hr.get(prob)
        U = max(float(row["bar_ms"]) / float(row["bound_ms"]), 1.0) if row else None
        (d / "screen.yaml").write_text(f"""initial: {KB / '.cache' / 'programs' / (prob + '.py')}
evaluator: {KB / 'evaluator.py'}
models: {{sonnet: {KB / 'config_sonnet.yaml'}, haiku: {KB / 'config_haiku.yaml'}}}
samples: {{sonnet: 30, haiku: 60}}
bound: {U if U is not None else 'null'}
pricing: {a.pricing}
probe: {{parents: 3, children: 5}}
noise: {{top: 3, repeats: 5}}
env: {{KB_PROBLEM: {kb}, KB_HOST: {os.environ.get('KB_HOST', 'ceres.local')}, AWS_PROFILE: aws, AWS_REGION: us-west-2}}
""")
        print(prob, "screening, U =", U, flush=True)
        p = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "screen", str(d / "screen.yaml"),
                            "--out", str(d / "screen")], capture_output=True, text=True, env=env)
        (d / "screen.log").write_text(p.stdout + p.stderr)
        print(prob, "exit", p.returncode, (p.stdout.splitlines() or [""])[-1][:200], flush=True)


if __name__ == "__main__":
    main()
