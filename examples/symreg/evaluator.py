# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""
Evaluator for symbolic regression on a hidden formula (#153, study phase 4).

The hidden formula y = g(x1, x2, x3) comes from ``problem.py``, from the first generator seed
that passes its frozen filters (``SYMREG_PROBLEM`` overrides it, for tests). The prompt shows 64
noiseless (x, y) pairs from [1, 3]^3. A candidate defines ``f(x1, x2, x3) -> float``, and is
scored on points it never sees, drawn uniformly from the wider box [0.5, 4]^3:

    combined_score = mean over evaluation seeds of max(0, 1 - NMSE),
    NMSE = mean((f - g)^2) / var(g) over 2000 points per seed

The generating formula scores 1.0, so the bound U = 1 is achieved (#129). A constant scores 0, and
so does anything with a non-finite or non-real value at any point. About 81% of the box lies
outside the shown range, so a curve fitted to the shown points has to extrapolate. A quadratic
least-squares fit (the initial program) scores about 0.38.

A candidate runs in its own process per seed, with ``SYMREG_EVAL_TIME_S`` (default 10) of CPU
time, under the kissing example's static guard. Training seeds are 0 and 1;
``evaluate_heldout(seed)`` uses 1000·(seed+1) and 1000·(seed+1)+1.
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
           "dataclasses", "heapq", "fractions", "__future__"}
BANNED = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
          "delattr", "input", "breakpoint", "os", "sys", "subprocess", "socket", "importlib", "builtins"}


def _problem():
    spec = importlib.util.spec_from_file_location("symreg_problem", HERE / "problem.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _problem()


def problem_seed() -> int:
    s = os.environ.get("SYMREG_PROBLEM", "").strip()
    return int(s) if s else P.problem_seed()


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
        elif isinstance(node, ast.Name) and node.id in BANNED:
            return f"name {node.id!r} is not allowed"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"attribute {node.attr!r} is not allowed"
        elif isinstance(node, ast.FunctionDef) and node.name == "f":
            has = True
    return None if has else "no f(x1, x2, x3) function"


def score(program_path: str, seeds: list[int]) -> dict:
    code = Path(program_path).read_text()
    reason = check_source(code)
    if reason:
        return {"combined_score": 0.0, "error": reason}
    ps = problem_seed()
    _, terms = P.formula(ps)
    limit = float(os.environ.get("SYMREG_EVAL_TIME_S", "10"))
    with tempfile.TemporaryDirectory(prefix="symreg-eval-") as tmp:
        cand = Path(tmp) / "candidate.py"
        cand.write_text(code)

        def one(seed):
            xs = P.eval_points(ps, seed)
            pts, out = Path(tmp) / f"{seed}.points.json", Path(tmp) / f"{seed}.json"
            pts.write_text(json.dumps(xs))
            try:
                subprocess.run([sys.executable, "-I", str(HERE / "worker.py"), str(cand), str(pts), str(out),
                                str(limit)], capture_output=True, text=True, timeout=4 * limit + 60)
            except subprocess.TimeoutExpired:
                return xs, {"error": "worker over its wall-clock backstop", "backstop": True}
            return xs, (json.loads(out.read_text()) if out.exists() else None)

        with ThreadPoolExecutor(len(seeds)) as ex:
            parts = list(ex.map(one, seeds))
    if any(r is None for _, r in parts):
        return {"combined_score": 0.0, "evaluator_failed": 1.0, "error": "a worker gave no result"}
    if any(r.get("backstop") for _, r in parts):          # host load, not the candidate
        return {"combined_score": 0.0, "evaluator_failed": 1.0, "error": "a worker passed its wall-clock backstop"}
    scores, errors = [], []
    for seed, (xs, r) in zip(seeds, parts):
        if "error" in r:
            scores.append(0.0)
            errors.append(f"seed {seed}: {r['error']}")
            continue
        scores.append(P.nmse_score(r["pred"], [P.value(terms, x) for x in xs]))
    out = {"combined_score": sum(scores) / len(scores), "score_min": min(scores), "score_max": max(scores),
           "invalid": len(errors)}
    if errors:
        out["error"] = "; ".join(errors)[:600]
    return out


def evaluate(program_path: str) -> dict:
    return score(program_path, [0, 1])


def evaluate_heldout(program_path: str, seed: int = 0) -> dict:
    base = 1000 * (seed + 1)
    return score(program_path, [base, base + 1])
