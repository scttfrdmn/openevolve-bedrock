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

``SYMREG_HOST=HOST`` runs the worker on HOST over ssh (BatchMode, so key auth only) under the host's
``python3 -I``. The CPU-time limit applies there, so a time-bounded candidate's score is the
host's. Unset (the default) runs it here.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import shlex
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


_BOOT = r"""
import json, os, subprocess, sys, tempfile
job = json.loads(sys.stdin.buffer.read().decode("utf-8"))
with tempfile.TemporaryDirectory(prefix="oeb-eval-") as d:
    for name, text in job["files"].items():
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            f.write(text)
    argv = [os.path.join(d, a["f"]) if isinstance(a, dict) else a for a in job["argv"]]
    subprocess.run([sys.executable, "-I", os.path.join(d, "worker.py")] + argv, cwd=d,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p = os.path.join(d, job["out"])
    if os.path.exists(p):
        with open(p, "rb") as f:
            sys.stdout.buffer.write(f.read())
"""


def _run_worker(args: list, out: Path, timeout: float) -> None:
    """Run worker.py with ``args`` (Path args are files) here, or on ``$SYMREG_HOST`` over ssh.

    Remote: the worker and its input files go over stdin. The worker runs under the host's
    ``python3 -I`` in a temporary directory, and ``out`` comes back on stdout. If the host or
    ssh fails, ``out`` is left absent, and the caller scores that as the evaluator's failure.
    Past ``timeout`` this raises ``subprocess.TimeoutExpired`` in both modes."""
    host = os.environ.get("SYMREG_HOST")
    if not host:
        subprocess.run([sys.executable, "-I", str(HERE / "worker.py"), *map(str, args)],
                       capture_output=True, text=True, timeout=timeout)
        return
    files, argv = {"worker.py": (HERE / "worker.py").read_text(encoding="utf-8")}, []
    for a in args:
        if isinstance(a, Path):
            if a != out:
                files[a.name] = a.read_text(encoding="utf-8")
            argv.append({"f": a.name})
        else:
            argv.append(str(a))
    job = json.dumps({"files": files, "argv": argv, "out": out.name})
    remote = f"timeout -k 5 {int(timeout)} python3 -I -c {shlex.quote(_BOOT)}"
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, remote],
                       input=job, capture_output=True, text=True, encoding="utf-8", timeout=timeout + 30)
    if p.returncode == 124:                              # the host's `timeout` fired: the backstop
        raise subprocess.TimeoutExpired(remote, timeout)
    if p.returncode == 0 and p.stdout.strip():
        out.write_text(p.stdout, encoding="utf-8")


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
                _run_worker([cand, pts, out, str(limit)], out, 4 * limit + 60)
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
