# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""
Evaluator for evolving a scheduling heuristic against an exact solver (issue #109, qsched case 2).

A candidate defines ``schedule(instance) -> {op_name: [start, engine]}``. An instance is
``{"name", "engines", "ops": [{"name", "dur": {engine: int}, "preds": [op name]}]}``, with ops
in a topological order. Each op runs on one engine from ``dur`` for that duration, engines run
one op at a time, and an op starts no earlier than all its preds end. Minimise the makespan.

    combined_score = mean over instances of reference / makespan       (0 for an invalid schedule)

The reference is CP-SAT's proved optimum where it has one, else its proved lower bound, so a
score is ≤ 1 and 1 means optimal (scttfrdmn/qsched#57, pinned at aa9cb86). Each schedule is
checked by qsched's independent oracle (``qsched.testcases.check_schedule``). Also reported:
``score_trn2gemm``, the family where every optimum is proved, and ``vs_cpsat``, the mean of
cpsat_makespan / makespan, which can exceed 1 where CP-SAT's 300 s answer is weak.

Instances: the 15 ``search`` instances for the run (stage 1: the 3 smallest); the 15 ``heldout``
instances for ``evaluate_heldout``. A candidate runs in its own process per instance,
``QSCHED_EVAL_JOBS`` (default 5) at a time, with ``QSCHED_EVAL_TIME_S`` (default 10) of CPU time
each. CPU time, not wall clock, so load on the machine doesn't change how much search fits. The
static guard allows only the standard library's pure-computation modules: no solver, no qsched,
no I/O.

Environment: ``QSCHED_HOME`` (default ~/src/qsched), ``QSCHED_EVAL_TIME_S``, ``QSCHED_EVAL_JOBS``.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
QSCHED = Path(os.environ.get("QSCHED_HOME", Path.home() / "src" / "qsched"))
CASE2 = QSCHED / "testcases" / "openevolve" / "case2"
ALLOWED = {"heapq", "collections", "itertools", "math", "random", "functools", "bisect", "operator", "typing",
           "dataclasses", "time", "__future__"}      # time: to spend the per-instance limit on local search
BANNED = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
          "delattr", "input", "breakpoint", "os", "sys", "subprocess", "socket", "importlib", "builtins"}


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
        elif isinstance(node, ast.FunctionDef) and node.name == "schedule":
            has = True
    return None if has else "no schedule(instance) function"


def _index():
    return json.loads((CASE2 / "index.json").read_text())["instances"]


def _reference(i: dict) -> float:
    return float(i["cpsat_makespan"] if i["cpsat_proved_optimal"] else i["cpsat_bound"])


def score(program_path: str, split: str, smallest: int | None = None) -> dict:
    code = Path(program_path).read_text()
    reason = check_source(code)
    if reason:
        return {"combined_score": 0.0, "error": reason}
    sys.path.insert(0, str(QSCHED))
    from qsched.testcases import check_schedule
    import gzip
    rows = sorted([i for i in _index() if i["split"] == split], key=lambda i: i["ops"])
    if smallest:
        rows = rows[:smallest]
    limit = float(os.environ.get("QSCHED_EVAL_TIME_S", "10"))
    jobs = int(os.environ.get("QSCHED_EVAL_JOBS", "5"))
    from concurrent.futures import ThreadPoolExecutor
    with tempfile.TemporaryDirectory(prefix="qsched-eval-") as tmp:
        cand = Path(tmp) / "candidate.py"
        cand.write_text(code)

        def one(i):                               # one worker process per instance, `jobs` at a time
            out = Path(tmp) / f"{i['name']}.json"
            try:
                subprocess.run([sys.executable, "-I", str(HERE / "worker.py"), str(cand), str(out), str(limit),
                                str(CASE2 / "instances" / f"{i['name']}.json.gz")],
                               capture_output=True, text=True, timeout=4 * limit + 60)   # wall backstop
            except subprocess.TimeoutExpired:
                return {i["name"]: {"error": "worker over its wall-clock backstop"}}
            return json.loads(out.read_text()) if out.exists() else None

        with ThreadPoolExecutor(jobs) as ex:
            parts = list(ex.map(one, rows))
        if any(p is None for p in parts):
            return {"combined_score": 0.0, "evaluator_failed": 1.0, "error": "a worker gave no result"}
        res = {}
        for p in parts:
            res.update(p)
    if "__load__" in res:
        return {"combined_score": 0.0, "error": "load failed: " + res["__load__"]["error"]}
    per, vs, fam, errors = [], [], [], []
    for i in rows:
        r = res.get(i["name"], {"error": "missing"})
        if "error" in r:
            per.append(0.0)
            errors.append(f"{i['name']}: {r['error']}")
            continue
        inst = json.loads(gzip.open(CASE2 / "instances" / f"{i['name']}.json.gz").read())["instance"]
        chk = check_schedule(inst, r["schedule"])
        if not chk.get("valid"):
            per.append(0.0)
            errors.append(f"{i['name']}: invalid schedule: {chk.get('error')}"[:200])
            continue
        m = float(chk["makespan"])
        per.append(_reference(i) / m)
        vs.append(float(i["cpsat_makespan"]) / m)
        if i["family"] == "trn2gemm":
            fam.append(_reference(i) / m)
    out = {"combined_score": sum(per) / len(per), "instances": len(rows), "invalid": len(errors),
           "vs_cpsat": sum(vs) / len(vs) if vs else 0.0}
    if fam:
        out["score_trn2gemm"] = sum(fam) / len(fam)
    if errors:
        out["error"] = "; ".join(errors[:3])[:600]
    return out


def evaluate_stage1(program_path: str) -> dict:
    return score(program_path, "search", smallest=3)


def evaluate_stage2(program_path: str) -> dict:
    return score(program_path, "search")


def evaluate(program_path: str) -> dict:
    s1 = evaluate_stage1(program_path)
    return s1 if s1["combined_score"] == 0 else evaluate_stage2(program_path)


def evaluate_heldout(program_path: str, seed: int = 0) -> dict:
    """The 15 held-out instances. Scores are deterministic, so ``seed`` is unused."""
    return score(program_path, "heldout")
