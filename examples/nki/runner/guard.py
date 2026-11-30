# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""
Static guard for LLM-written NKI candidates (issue #34). Runs on the Mac (stage 1) and again on
the trn2 host before the candidate is executed. On the host the user can write every lane's data,
and the instance role reaches the shared S3 bucket, so this guard is the control. Anything not
plainly an NKI kernel is refused.

Allowed:
- ``import nki``, ``import nki.language [as x]``, ``import nki.isa [as x]``,
  ``from nki import jit, language, isa``, ``import math``, ``from math import <names>``;
- module-level constants, function definitions, and an ``@nki.jit`` kernel named ``kernel``
  (or ``KERNEL = <kernel>``).

Refused: any other import; classes; decorators other than ``nki.jit``; any attribute or name
beginning with ``_``; ``open``/``exec``/``eval``/``compile``/``getattr``/... ; names of system
modules; lower-precision dtypes (the operation is float32, #71); ``nl.shared_constant``, which can
read a file. On the host, ``check(code, modules)`` also refuses an attribute of an NKI module
that is not in its ``__all__``, or that is itself a module (no ``nl.np.save``).
"""

from __future__ import annotations

import ast
import types

ALLOWED_IMPORTS = {"nki", "nki.language", "nki.isa", "math"}
ALLOWED_FROM = {"nki": {"jit", "language", "isa"}, "math": None, "__future__": {"annotations"}}
NKI_ROOT_ATTRS = {"jit", "language", "isa"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
                "delattr", "hasattr", "input", "breakpoint", "help", "exit", "quit", "memoryview", "type", "object",
                "super", "dir", "id", "classmethod", "staticmethod", "property", "os", "sys", "subprocess", "socket",
                "shutil", "pathlib", "boto3", "botocore", "ctypes", "builtins", "importlib", "pickle", "marshal",
                "signal", "threading", "multiprocessing", "io", "tempfile", "urllib", "requests", "http"}
BANNED_ATTRS = {"shared_constant"}
LOW_PRECISION = ("bfloat16", "float16", "float8", "fp8", "bf16", "fp16", "tfloat32")


def check(code: str, modules: dict | None = None) -> str | None:
    """The reason ``code`` is refused, or None. ``modules`` maps the NKI module names to the
    imported modules (host side), for the dynamic attribute check."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"syntax error: {e}"
    aliases: dict[str, str] = {}                 # local name -> module name ("nl" -> "nki.language")
    has_kernel = False
    for node in tree.body:                       # top level: imports, defs, assignments, docstring only
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.Assign, ast.AnnAssign)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        return f"top-level {type(node).__name__} is not allowed (imports, constants and functions only)"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in ALLOWED_IMPORTS:
                    return f"import of {a.name!r} is not allowed (nki, nki.language, nki.isa and math only)"
                aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            allowed = ALLOWED_FROM.get(node.module or "", set())
            for a in node.names:
                if a.name == "*" or (allowed is not None and a.name not in allowed):
                    return f"'from {node.module} import {a.name}' is not allowed"
                if node.module == "nki" and a.name in ("language", "isa"):
                    aliases[a.asname or a.name] = f"nki.{a.name}"
        elif isinstance(node, ast.ClassDef):
            return "classes are not allowed"
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            return "global/nonlocal is not allowed"
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES or node.id.startswith("_"):
                return f"name {node.id!r} is not allowed"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                return f"attribute {node.attr!r} is not allowed (no names beginning with _)"
            if node.attr in BANNED_ATTRS:
                return f"attribute {node.attr!r} is not allowed"
            if isinstance(node.value, ast.Name) and aliases.get(node.value.id) == "nki" and node.attr not in NKI_ROOT_ATTRS:
                return f"nki.{node.attr} is not allowed (nki.jit, nki.language, nki.isa only)"
        elif isinstance(node, ast.FunctionDef):
            if node.name.startswith("_"):
                return f"function name {node.name!r} is not allowed"
            for d in node.decorator_list:
                src = ast.unparse(d)
                if src not in ("nki.jit", "jit"):
                    return f"decorator {src!r} is not allowed (only @nki.jit)"
                has_kernel = True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            return "strings containing '__' are not allowed"
    if not has_kernel:
        return "no @nki.jit kernel found"
    if not any(isinstance(n, ast.FunctionDef) and n.name == "kernel" for n in tree.body) and "KERNEL" not in code:
        return "the program must define the kernel as `kernel` (or set KERNEL = <your kernel>)"
    low = [t for t in LOW_PRECISION if t in code]
    if low:
        return f"lower-precision dtype {low[0]!r} is not allowed: compute in float32"
    if modules:                                   # host side: attributes must be public, non-module NKI API
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases:
                mod = modules.get(aliases[node.value.id])
                if mod is None:
                    continue
                public = getattr(mod, "__all__", None)
                val = getattr(mod, node.attr, None)
                if isinstance(val, types.ModuleType) and aliases[node.value.id] != "nki":
                    return f"{aliases[node.value.id]}.{node.attr} is a module and not allowed"
                if public is not None and node.attr not in public and aliases[node.value.id] != "nki":
                    return f"{aliases[node.value.id]}.{node.attr} is not part of its public API"
    return None
