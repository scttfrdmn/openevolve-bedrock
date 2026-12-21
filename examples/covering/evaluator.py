# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""
Evaluator for a (18, 7, 4) covering design (#153, study phase 4).

A candidate defines ``construct(seed) -> list of blocks``, each block 7 distinct ints from
0..17 (any iterable; it is read as a list). The blocks are a covering when every 4-subset of
{0, ..., 17} lies inside at least one block. The check is exact: all C(18,4) = 3060 four-subsets.

    combined_score = mean over seeds of 126 / (number of blocks)     (0 if not a covering)

126 is the best-known C(18,7,4). It was set by Chaoying Dai, Ben Li and Michel Toulouse in 2006,
the eighth improvement on the 157 published in 1996. It is still the record in the La Jolla
Covering Repository's 2026-04 snapshot (D. Gordon, CC-BY-4.0, doi:10.5281/zenodo.10779736),
so U = 1 is achieved (#129). The lower bound there is 111. The parameters were chosen by a rule frozen
before any screen (#153): t = 4, v <= 22, 100-160 blocks, not proved optimal, and the most
recorded improvements. Lists longer than ``MAX_BLOCKS`` are rejected without a check.

A candidate runs in its own process per seed, with ``COVERING_EVAL_TIME_S`` (default 20) of CPU
time, under the kissing example's static guard. Training seeds are 0 and 1;
``evaluate_heldout(seed)`` uses 1000·(seed+1) and 1000·(seed+1)+1.

``COVERING_HOST=HOST`` runs the worker on HOST over ssh (BatchMode, so key auth only) under the host's
``python3 -I``. The CPU-time limit applies there, so a time-bounded candidate's score is the
host's. Unset (the default) runs it here.
"""

from __future__ import annotations

import ast
import itertools
import json
import os
import shlex
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
V, K, T = 18, 7, 4
RECORD = 126            # best-known C(18,7,4), the bound U = 1 in score units
LOWER = 111             # the repository's lower bound
MAX_BLOCKS = 1000
ALLOWED = {"collections", "itertools", "math", "random", "functools", "bisect", "operator", "typing",
           "dataclasses", "time", "heapq", "fractions", "array", "__future__"}
BANNED = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
          "delattr", "input", "breakpoint", "os", "sys", "subprocess", "socket", "importlib", "builtins"}
TSETS = list(itertools.combinations(range(V), T))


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
        elif isinstance(node, ast.FunctionDef) and node.name == "construct":
            has = True
    return None if has else "no construct(seed) function"


def check_cover(blocks) -> tuple[int, str | None, dict]:
    """(number of blocks, reason it's not a covering or None, details). Exact."""
    if not isinstance(blocks, list):
        return 0, "construct() must return a list of blocks", {}
    if not blocks:
        return 0, "no blocks", {}
    if len(blocks) > MAX_BLOCKS:
        return 0, f"{len(blocks)} blocks is more than the {MAX_BLOCKS} accepted", {}
    covered = set()
    for i, b in enumerate(blocks):
        if not isinstance(b, list) or len(b) != K:
            return 0, f"block {i} is not a list of {K} points", {}
        if not all(type(p) is int for p in b):            # bool and float are not int here
            return 0, f"block {i} has a non-integer point", {}
        if any(p < 0 or p >= V for p in b):
            return 0, f"block {i} has a point outside 0..{V - 1}", {}
        if len(set(b)) != K:
            return 0, f"block {i} repeats a point", {}
        covered.update(itertools.combinations(sorted(b), T))
    missing = len(TSETS) - len(covered)
    if missing:
        first = next(s for s in TSETS if s not in covered)
        return 0, f"{missing} of the {len(TSETS)} 4-subsets are not covered, e.g. {list(first)}", {"missing": missing}
    return len(blocks), None, {}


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
    """Run worker.py with ``args`` (Path args are files) here, or on ``$COVERING_HOST`` over ssh.

    Remote: the worker and its input files go over stdin. The worker runs under the host's
    ``python3 -I`` in a temporary directory, and ``out`` comes back on stdout. If the host or
    ssh fails, ``out`` is left absent, and the caller scores that as the evaluator's failure.
    Past ``timeout`` this raises ``subprocess.TimeoutExpired`` in both modes."""
    host = os.environ.get("COVERING_HOST")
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
    limit = float(os.environ.get("COVERING_EVAL_TIME_S", "20"))
    with tempfile.TemporaryDirectory(prefix="covering-eval-") as tmp:
        cand = Path(tmp) / "candidate.py"
        cand.write_text(code)

        def one(seed):
            out = Path(tmp) / f"{seed}.json"
            try:
                _run_worker([cand, out, str(limit), str(seed)], out, 4 * limit + 60)
            except subprocess.TimeoutExpired:
                return {"error": "worker over its wall-clock backstop", "backstop": True}
            return json.loads(out.read_text()) if out.exists() else None

        with ThreadPoolExecutor(len(seeds)) as ex:
            parts = list(ex.map(one, seeds))
    if any(p is None for p in parts):
        return {"combined_score": 0.0, "evaluator_failed": 1.0, "error": "a worker gave no result"}
    if any(p.get("backstop") for p in parts):           # host load, not the candidate
        return {"combined_score": 0.0, "evaluator_failed": 1.0, "error": "a worker passed its wall-clock backstop"}
    scores, sizes, errors, missing = [], [], [], 0
    for seed, r in zip(seeds, parts):
        if "error" in r:
            scores.append(0.0)
            errors.append(f"seed {seed}: {r['error']}")
            continue
        n, why, det = check_cover(r["blocks"])
        missing = max(missing, det.get("missing", 0))
        if why:
            scores.append(0.0)
            errors.append(f"seed {seed}: {why}")
        else:
            scores.append(RECORD / n)
            sizes.append(n)
    out = {"combined_score": sum(scores) / len(scores), "invalid": len(errors)}
    if sizes:
        out["blocks_min"], out["blocks_max"] = min(sizes), max(sizes)
    if missing:
        out["missing"] = missing
    if errors:
        out["error"] = "; ".join(errors)[:600]
    return out


def evaluate(program_path: str) -> dict:
    return score(program_path, [0, 1])


def evaluate_heldout(program_path: str, seed: int = 0) -> dict:
    base = 1000 * (seed + 1)
    return score(program_path, [base, base + 1])
