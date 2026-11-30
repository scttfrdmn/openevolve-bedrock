# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""
Evaluator for evolving an NKI kernel on a shared trn2 (issue #34).

A candidate is a Python file defining an ``@nki.jit`` kernel (see the problem's initial
program). Stage 1 is a static check on this machine. Stage 2 sends the candidate through an
S3 queue to ``runner/oe_runner.py`` on the trn2 host. The runner compiles it, checks it against
the NumPy reference on fresh inputs, and times it against the bar: the same op compiled by
the Neuron compiler from PyTorch, timed in the same process. It then returns:

    combined_score = bar_latency / candidate_latency      (0 if wrong or rejected)

A missing answer (runner down, worker died, over the cap) is ``evaluator_failed``, not a score
of 0 (#47).

Environment:

    OE_NKI_ROOT      queue root, s3://bucket/prefix or a local directory (tests)
    OE_NKI_REGION    S3 region (default ap-southeast-4)
    OE_NKI_GEN       queue prefix for this run (default: a fresh one per process)
    OE_NKI_PROBLEM   problem name (default rmsnorm)
    OE_NKI_TIMEOUT   seconds to wait for a result (default 1500)
"""

from __future__ import annotations

import ast
import json
import os
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
_GEN = os.environ.get("OE_NKI_GEN") or f"g{int(time.time())}-{uuid.uuid4().hex[:6]}"

FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
                   "getattr", "setattr", "delattr", "input", "breakpoint"}
FORBIDDEN_MODULES = {"os", "sys", "subprocess", "socket", "importlib", "builtins", "ctypes", "pathlib",
                     "shutil", "pickle", "time", "threading", "multiprocessing", "torch", "torch_neuronx",
                     "torch_xla", "jax", "boto3", "requests", "urllib"}
ALLOWED_TOP = {"nki", "neuronxcc", "numpy", "math", "functools", "itertools", "typing", "__future__"}


def check_source(code: str) -> str | None:
    """Reason the candidate is rejected before it reaches the device, or None."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"syntax error: {e}"
    has_kernel = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for n in names:
                top = n.split(".")[0]
                if top in FORBIDDEN_MODULES or top not in ALLOWED_TOP:
                    return f"import of {n!r} is not allowed (NKI, NumPy and the standard math modules only)"
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return f"use of {node.id!r} is not allowed"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr not in ("__init__",):
            return f"dunder attribute {node.attr!r} is not allowed"
        elif isinstance(node, ast.FunctionDef):
            for d in node.decorator_list:
                src = ast.unparse(d)
                if "jit" in src or "baremetal" in src:
                    has_kernel = True
    if not has_kernel:
        return "no @nki.jit kernel found"
    low = [t for t in ("bfloat16", "float16", "float8", "fp8", "bf16", "fp16", "tfloat32") if t in code]
    if low:                                              # the operation is fixed at float32 (#71)
        return f"lower-precision dtype {low[0]!r} is not allowed: compute in float32"
    if "def kernel" not in code and "KERNEL =" not in code:
        return "the program must define the kernel as `kernel` (or set KERNEL = <your kernel>)"
    return None


class _Queue:
    def __init__(self):
        import sys
        sys.path.insert(0, str(HERE / "runner"))
        os.environ.setdefault("OE_REGION", os.environ.get("OE_NKI_REGION", "ap-southeast-4"))
        from oe_runner import Store
        self.store = Store(os.environ.get("OE_NKI_ROOT", "s3://trnsci-window-apse4-ff461a53/oe"))


def _remote(code: str, problem: str) -> dict:
    q = _Queue().store
    cand = uuid.uuid4().hex[:12]
    rel = f"{_GEN}/{cand}"
    q.put_text(f"in/{rel}.json", json.dumps({"problem": problem}))
    q.put_text(f"in/{rel}.py", code)                 # the .py last: the runner keys on it
    deadline = time.time() + float(os.environ.get("OE_NKI_TIMEOUT", "1500"))
    poll = float(os.environ.get("OE_NKI_POLL_S", "3"))
    while time.time() < deadline:
        if f"out/{rel}.done" in q.list(f"out/{_GEN}/"):
            tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"oe-nki-{cand}.json"
            q.get(f"out/{rel}.json", tmp)
            res = json.loads(tmp.read_text())
            tmp.unlink(missing_ok=True)
            return res
        time.sleep(poll)
    return {"combined_score": 0.0, "evaluator_failed": 1.0,
            "error": f"no result from the trn2 runner within {os.environ.get('OE_NKI_TIMEOUT', '1500')} s"}


def _numeric(res: dict) -> dict:
    out = {k: float(v) for k, v in res.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    out["combined_score"] = float(res.get("combined_score") or 0.0)
    if res.get("error"):
        out["error"] = str(res["error"])[:1500]
    return out


def evaluate_stage1(program_path: str) -> dict:
    reason = check_source(Path(program_path).read_text())
    if reason:
        return {"combined_score": 0.0, "error": reason}
    return {"combined_score": 1.0}


def evaluate_stage2(program_path: str) -> dict:
    code = Path(program_path).read_text()
    reason = check_source(code)
    if reason:
        return {"combined_score": 0.0, "error": reason}
    return _numeric(_remote(code, os.environ.get("OE_NKI_PROBLEM", "rmsnorm")))


def evaluate(program_path: str) -> dict:
    s1 = evaluate_stage1(program_path)
    return s1 if s1["combined_score"] == 0 else evaluate_stage2(program_path)
