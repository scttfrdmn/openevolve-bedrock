# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""
Evaluator for evolving an 11-dimensional kissing configuration (issue #97).

A candidate defines ``construct(seed) -> list of 11-integer vectors``. A set C ⊂ Z^11 is valid
when 0 ∉ C and min over x ≠ y of |x − y|² ≥ max over x of |x|². Then the unit spheres centred at
2x/|x| all touch the unit sphere at the origin without overlapping, so |C| is a kissing
configuration: for |x| ≤ |y|, |x − y|² ≥ |y|² gives cos θ ≤ |x| / 2|y| ≤ 1/2. This is the lemma
behind AlphaEvolve's 593 (2025). The check is exact, in integer arithmetic.

    combined_score = mean over seeds of |C| / 593        (0 for an invalid set)

593 is the best-known value in 11 dimensions, so the bound is achieved, as phase 3 of the study
requires (#129). The upper bound is 868, and more vectors than that are rejected without a check.

A candidate runs in its own process per seed, with ``KISSING_EVAL_TIME_S`` (default 20) of CPU
time. The static guard allows only the standard library's pure-computation modules. Training
seeds are 0 and 1; ``evaluate_heldout(seed)`` uses 1000·(seed+1) and 1000·(seed+1)+1.

``KISSING_TRANSFORM=<seed>`` selects the disguised problem (#135): the same condition with
Q(v) = |Tv|^2 for the fixed unimodular T of ``transform.py``, so published constructions don't
apply as written while 593 stays achievable (``config_disguised.yaml``).
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIM = 11
BEST_KNOWN = 593          # AlphaEvolve (2025); the bound U = 1 in score units
UPPER = 868               # the best upper bound on the 11-D kissing number
MAX_ABS = 2 ** 31         # coordinate cap, to keep the exact check cheap
ALLOWED = {"collections", "itertools", "math", "random", "functools", "bisect", "operator", "typing",
           "dataclasses", "time", "heapq", "fractions", "__future__"}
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
            if isinstance(node, ast.ImportFrom) and any(a.name == "sleep" for a in node.names):
                return "time.sleep is not allowed"
        elif isinstance(node, ast.Name) and node.id in BANNED:
            return f"name {node.id!r} is not allowed"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"attribute {node.attr!r} is not allowed"
        elif isinstance(node, ast.Attribute) and node.attr == "sleep":
            # The CPU limit can't see a sleep; without one, only host load reaches the wall backstop.
            return "time.sleep is not allowed"
        elif isinstance(node, ast.FunctionDef) and node.name == "construct":
            has = True
    return None if has else "no construct(seed) function"


def transform():
    """``KISSING_TRANSFORM=<seed>``: the disguised problem (#135), checked on {Ty}; else None."""
    seed = os.environ.get("KISSING_TRANSFORM", "").strip()
    if not seed:
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location("kissing_transform", HERE / "transform.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.unimodular(int(seed))


def check_set(vectors, T=None) -> tuple[int, str | None, dict]:
    """(|C|, reason it's invalid or None, details). Exact: integers only. With T (the disguised
    problem, #135) the condition is checked on {Ty}, i.e. with Q(v) = |Tv|^2."""
    if not isinstance(vectors, list):
        return 0, "construct() must return a list of vectors", {}
    if len(vectors) > UPPER:
        return 0, f"{len(vectors)} vectors is more than the upper bound {UPPER}", {}
    if not vectors:
        return 0, "empty set", {}
    C = []
    for k, v in enumerate(vectors):
        if not isinstance(v, list) or len(v) != DIM:
            return 0, f"vector {k} is not a list of {DIM} coordinates", {}
        if not all(type(c) is int for c in v):          # bool and float are not int here
            return 0, f"vector {k} has a non-integer coordinate", {}
        if any(abs(c) > MAX_ABS for c in v):
            return 0, f"vector {k} has a coordinate beyond ±2^31", {}
        C.append(tuple(v) if T is None else tuple(sum(a * b for a, b in zip(row, v)) for row in T))
    norms = [sum(c * c for c in v) for v in C]
    if min(norms) == 0:
        return 0, "the zero vector is in the set", {}
    M = max(norms)
    bad, closest = 0, None
    n = len(C)
    for i in range(n):
        xi, ni = C[i], norms[i]
        for j in range(i + 1, n):
            xj = C[j]
            d2 = ni + norms[j] - 2 * sum(a * b for a, b in zip(xi, xj))
            if d2 < M:
                bad += 1
                if closest is None or d2 < closest[0]:
                    closest = (d2, i, j)
    if bad:
        d2, i, j = closest
        q = "|x{i} - x{j}|^2" if T is None else "Q(y{i} - y{j})"
        return 0, (f"{bad} pairs closer than the largest norm: {q.format(i=i, j=j)} = {d2} < "
                   f"max {'|x|^2' if T is None else 'Q(z)'} = {M}"), {"violations": bad}
    return n, None, {"max_norm2": M}


def score(program_path: str, seeds: list[int]) -> dict:
    code = Path(program_path).read_text()
    reason = check_source(code)
    if reason:
        return {"combined_score": 0.0, "error": reason}
    limit = float(os.environ.get("KISSING_EVAL_TIME_S", "20"))
    with tempfile.TemporaryDirectory(prefix="kissing-eval-") as tmp:
        cand = Path(tmp) / "candidate.py"
        cand.write_text(code)

        def one(seed):
            out = Path(tmp) / f"{seed}.json"
            try:
                subprocess.run([sys.executable, "-I", str(HERE / "worker.py"), str(cand), str(out), str(limit),
                                str(seed)], capture_output=True, text=True, timeout=4 * limit + 60)
            except subprocess.TimeoutExpired:
                return {"error": "worker over its wall-clock backstop", "backstop": True}
            return json.loads(out.read_text()) if out.exists() else None

        with ThreadPoolExecutor(len(seeds)) as ex:
            parts = list(ex.map(one, seeds))
    if any(p is None for p in parts):
        return {"combined_score": 0.0, "evaluator_failed": 1.0, "error": "a worker gave no result"}
    if any(p.get("backstop") for p in parts):           # host load, not the candidate: retried under integrity
        return {"combined_score": 0.0, "evaluator_failed": 1.0, "error": "a worker passed its wall-clock backstop"}
    sizes, errors, worst_viol, T = [], [], 0, transform()
    for seed, r in zip(seeds, parts):
        if "error" in r:
            sizes.append(0)
            errors.append(f"seed {seed}: {r['error']}")
            continue
        n, why, det = check_set(r["vectors"], T)
        sizes.append(n)
        worst_viol = max(worst_viol, det.get("violations", 0))
        if why:
            errors.append(f"seed {seed}: {why}")
    out = {"combined_score": sum(sizes) / len(sizes) / BEST_KNOWN, "size_min": min(sizes),
           "size_max": max(sizes), "invalid": len(errors)}
    if worst_viol:
        out["violations"] = worst_viol
    if errors:
        out["error"] = "; ".join(errors)[:600]
    return out


def evaluate(program_path: str) -> dict:
    return score(program_path, [0, 1])


def evaluate_heldout(program_path: str, seed: int = 0) -> dict:
    base = 1000 * (seed + 1)
    return score(program_path, [base, base + 1])
