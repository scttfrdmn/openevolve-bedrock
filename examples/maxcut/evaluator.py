# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""
Evaluator for a max-cut heuristic on sparse spin-glass graphs (#153, study phase 4).

A candidate defines ``solve(n, edges, seed) -> list of n values in {0, 1}``. Each evaluation seed
gives 3 instances from ``problem.py``: random 3-regular graphs on 400 vertices with edge weights
+1 or -1. The cut value is the sum of w over edges whose ends are on different sides.

    combined_score = mean over the 6 instances (2 seeds x 3) of max(0, cut / best-known cut)

The best-known cut of every training and held-out instance is stored with its assignment in
``best_known.json`` (CP-SAT and long annealing runs, ``make_best_known.py``). The tests recompute
it, so U = 1 is achieved (#129). A cut above the best-known scores above 1. All-zeros cuts nothing
and scores 0.

Each solve call has ``MAXCUT_CALL_TIME_S`` (default 2.5) of CPU time, and so does module load. The
prompt asks for 2 s per call, which leaves a margin. The static guard is the kissing example's.
Training seeds are 0 and 1; ``evaluate_heldout(seed)`` uses 1000·(seed+1) and 1000·(seed+1)+1.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALLOWED = {"collections", "itertools", "math", "random", "functools", "bisect", "operator", "typing",
           "dataclasses", "time", "heapq", "fractions", "array", "__future__"}
BANNED = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
          "delattr", "input", "breakpoint", "os", "sys", "subprocess", "socket", "importlib", "builtins"}


def _problem():
    spec = importlib.util.spec_from_file_location("maxcut_problem", HERE / "problem.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _problem()


def best_known() -> dict[int, list[int]]:
    data = json.loads((HERE / "best_known.json").read_text())["instances"]
    return {int(s): [r["cut"] for r in rows] for s, rows in data.items()}


def check_source(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"syntax error: {e}"
    has = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for m in mods:
                if m.split(".")[0] not in ALLOWED:
                    return f"import of {m!r} is not allowed (standard-library computation modules only)"
            if isinstance(node, ast.ImportFrom) and any(a.name == "sleep" for a in node.names):
                return "time.sleep is not allowed"
        elif isinstance(node, ast.Name) and node.id in BANNED:
            return f"name {node.id!r} is not allowed"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"attribute {node.attr!r} is not allowed"
        elif isinstance(node, ast.Attribute) and node.attr == "sleep":
            return "time.sleep is not allowed"
        elif isinstance(node, ast.FunctionDef) and node.name == "solve":
            has = True
    return None if has else "no solve(n, edges, seed) function"


def score(program_path: str, seeds: list[int]) -> dict:
    code = Path(program_path).read_text()
    reason = check_source(code)
    if reason:
        return {"combined_score": 0.0, "error": reason}
    bk = best_known()
    limit = float(os.environ.get("MAXCUT_CALL_TIME_S", "2.5"))
    with tempfile.TemporaryDirectory(prefix="maxcut-eval-") as tmp:
        cand = Path(tmp) / "candidate.py"
        cand.write_text(code)

        def one(seed):
            graphs = P.instances(seed)
            inst, out = Path(tmp) / f"{seed}.graphs.json", Path(tmp) / f"{seed}.json"
            inst.write_text(json.dumps(graphs))
            try:
                subprocess.run([sys.executable, "-I", str(HERE / "worker.py"), str(cand), str(inst), str(out),
                                str(limit), str(seed)], capture_output=True, text=True,
                               timeout=4 * limit * (P.K + 1) + 60)
            except subprocess.TimeoutExpired:
                return graphs, {"error": "worker over its wall-clock backstop", "backstop": True}
            return graphs, (json.loads(out.read_text()) if out.exists() else None)

        with ThreadPoolExecutor(len(seeds)) as ex:
            parts = list(ex.map(one, seeds))
    if any(r is None for _, r in parts):
        return {"combined_score": 0.0, "evaluator_failed": 1.0, "error": "a worker gave no result"}
    if any(r.get("backstop") for _, r in parts):          # host load, not the candidate
        return {"combined_score": 0.0, "evaluator_failed": 1.0, "error": "a worker passed its wall-clock backstop"}
    ratios, errors, secs = [], [], []
    for seed, (graphs, r) in zip(seeds, parts):
        if "error" in r:
            ratios += [0.0] * len(graphs)
            errors.append(f"seed {seed}: {r['error']}")
            continue
        for (n, edges), x, b in zip(graphs, r["cuts"], bk[seed]):
            ratios.append(max(0.0, P.cut_value(edges, x) / b))
        secs += r["s"]
    out = {"combined_score": sum(ratios) / len(ratios), "ratio_min": min(ratios), "ratio_max": max(ratios),
           "invalid": len(errors)}
    if secs:
        out["call_s_max"] = max(secs)
    if errors:
        out["error"] = "; ".join(errors)[:600]
    return out


def evaluate(program_path: str) -> dict:
    return score(program_path, [0, 1])


def evaluate_heldout(program_path: str, seed: int = 0) -> dict:
    base = 1000 * (seed + 1)
    return score(program_path, [base, base + 1])
