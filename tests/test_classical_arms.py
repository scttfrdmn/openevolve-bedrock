# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""#137: the no-LLM arms' declared spaces (multigrid tuner, kissing search) render valid programs."""
import importlib.util
import itertools
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MG, KS = ROOT / "examples" / "multigrid", ROOT / "examples" / "kissing"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


mg_space, mg_ev = _load("mg_space", MG / "space.py"), _load("mg_ev_cls", MG / "evaluator.py")
MG_SRC = (MG / "initial_program.c").read_text()


def _configs(space, constraint, n=None):
    keys = list(space)
    allc = [dict(zip(keys, v)) for v in itertools.product(*(space[k]["values"] for k in keys))]
    return [c for c in allc if constraint(c)][:n]


def test_multigrid_space_renders_guard_clean_programs_and_the_default_is_the_bar():
    cs = _configs(mg_space.SPACE, mg_space.constraint)
    assert len(cs) > 1000
    for c in cs[:: max(1, len(cs) // 60)]:
        assert mg_ev.check_source(mg_space.render(c, MG_SRC)) is None, c
    bar = {"smoother": "jacobi", "omega": 0.857142857142857, "sor": 1.0, "nu1": 2, "nu2": 2, "gamma": 1, "coarsest": 1}
    r = mg_space.render(bar, MG_SRC)
    assert "vcycle(lv, l + 1, nlev);" in r and "#define NU1 2 " in r and "n > 1 &&" in r


def _gcc():
    for cc in ("gcc", "gcc-16", "gcc-15", "gcc-14", "gcc-13"):
        path = shutil.which(cc)
        if path and "clang" not in subprocess.run([path, "--version"], capture_output=True, text=True).stdout.lower():
            return path
    return None


@pytest.mark.skipif(_gcc() is None, reason="no gcc with OpenMP on PATH")
@pytest.mark.parametrize("c", [
    {"smoother": "jacobi", "omega": 0.8, "sor": 1.0, "nu1": 1, "nu2": 0, "gamma": 1, "coarsest": 1},
    {"smoother": "jacobi", "omega": 0.6, "sor": 1.0, "nu1": 3, "nu2": 1, "gamma": 2, "coarsest": 3},
    {"smoother": "rbgs", "omega": 0.8, "sor": 1.0, "nu1": 1, "nu2": 1, "gamma": 1, "coarsest": 1},
    {"smoother": "rbgs", "omega": 0.8, "sor": 1.4, "nu1": 0, "nu2": 2, "gamma": 2, "coarsest": 3},
])
def test_rendered_solvers_solve_every_instance_locally(tmp_path, c):
    cc, h, ni = _gcc(), MG / "harness", 31
    (tmp_path / "bar.c").write_text(mg_ev.bar_source())
    (tmp_path / "cand.c").write_text(mg_space.render(c, MG_SRC))
    for src, extra in ((h / "harness.c", []), (h / "problem.c", ["-ffp-contract=off"]), (tmp_path / "bar.c", [])):
        subprocess.run([cc, "-O2", "-fopenmp", f"-DNI={ni}", f"-I{h}", *extra, "-c", str(src), "-o",
                        str(tmp_path / (src.stem + ".o"))], check=True, capture_output=True)
    subprocess.run([cc, "-O2", "-fopenmp", "-include", str(h / "proto.h"), "-c", str(tmp_path / "cand.c"), "-o",
                    str(tmp_path / "cand.o")], check=True, capture_output=True)
    subprocess.run([cc, "-fopenmp", *(str(tmp_path / f"{s}.o") for s in ("harness", "problem", "bar", "cand")),
                    "-o", str(tmp_path / "h"), "-lm"], check=True, capture_output=True)
    p = subprocess.run([str(tmp_path / "h"), "eval", "0"], capture_output=True, timeout=300,
                       env={**os.environ, "OMP_NUM_THREADS": "4"})
    r = json.loads(p.stdout.decode().strip().splitlines()[-1])
    assert r["correct"] and r["max_rel_residual"] <= 1e-8, (c, r.get("error"))


ks_space, ks_ev = _load("ks_space", KS / "space.py"), _load("ks_ev_cls", KS / "evaluator.py")


def test_kissing_space_renders_guard_clean_programs():
    cs = _configs(ks_space.SPACE, lambda c: True)
    assert len(cs) == 5 * 3 * 5 * 4
    for c in cs:
        assert ks_ev.check_source(ks_space.render(c, "")) is None, c


@pytest.mark.parametrize("norm, expect", [(2, 220), (4, None)])
def test_kissing_search_returns_a_valid_set_from_one_shell(tmp_path, norm, expect):
    """Run construct() in-process with a short stop time; the set must pass the exact check."""
    f = tmp_path / "s.py"
    f.write_text(ks_space.render({"norm": norm, "pool": 1000, "remove": 2, "temp": 0.3}, "")
                 .replace("STOP_S = 11, ", "STOP_S = 11, ").replace(", 15.0\n", ", 1.0\n", 1))
    m = _load("ks_prog", f)
    vecs = m.construct(0)
    n, why, _ = ks_ev.check_set(vecs)
    assert why is None and all(sum(c * c for c in v) == norm for v in vecs)
    assert n == expect if expect else n > 22
