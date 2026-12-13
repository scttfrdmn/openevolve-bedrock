# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""examples/qsched (#109): the scheduling evaluator against qsched's case-2 references."""
import importlib.util
import os
from pathlib import Path

import pytest

EX = Path(__file__).resolve().parent.parent / "examples" / "qsched"
QS = Path(os.environ.get("QSCHED_HOME", Path.home() / "src" / "qsched"))
needs_qsched = pytest.mark.skipif(not (QS / "testcases" / "openevolve" / "case2" / "index.json").exists(),
                                  reason="qsched checkout with case 2 not present")


def _ev():
    spec = importlib.util.spec_from_file_location("qsched_evaluator", EX / "evaluator.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("code, why", [
    ("import os\ndef schedule(i):\n    return {}\n", "import of 'os'"),
    ("import qsched.classical\ndef schedule(i):\n    return {}\n", "import of 'qsched.classical'"),
    ("def schedule(i):\n    return eval('1')\n", "'eval'"),
    ("def other(i):\n    return {}\n", "no schedule"),
])
def test_guard(code, why):
    assert why in _ev().check_source(code)


@needs_qsched
def test_initial_program_scores_like_greedy_and_planted_defects_score_zero():
    ev = _ev()
    m = ev.evaluate_stage2(str(EX / "initial_program.py"))
    assert 0.75 < m["combined_score"] < 0.95 and m["invalid"] == 0 and 0.85 < m["score_trn2gemm"] < 0.95
    for bad in ("overlap", "missing", "null_forbidden"):
        assert ev.evaluate_stage2(str(EX / "selftest" / f"{bad}.py"))["combined_score"] == 0.0, bad


def test_time_is_allowed_for_time_bounded_search():
    """The prompt invites local search within the time limit; the first screen rejected 21 of 30 Sonnet
    samples for importing time (2026-12-13)."""
    assert _ev().check_source("import time\ndef schedule(i):\n    t0 = time.perf_counter()\n    return {}\n") is None


@needs_qsched
def test_limit_is_cpu_time_not_wall_clock(tmp_path, monkeypatch):
    """The per-instance limit counts the candidate's CPU time, so load on the machine doesn't
    change a score: a sleep passes, a spin fails (2026-12-13)."""
    monkeypatch.setenv("QSCHED_EVAL_TIME_S", "0.5")
    ev, init = _ev(), (EX / "initial_program.py").read_text()
    sleeper = tmp_path / "sleeper.py"
    sleeper.write_text("import time\n" + init.replace("def schedule(instance):", "def schedule(instance):\n    time.sleep(1.0)", 1))
    assert "time.sleep(1.0)" in sleeper.read_text()
    assert ev.evaluate_stage1(str(sleeper))["combined_score"] == ev.evaluate_stage1(str(EX / "initial_program.py"))["combined_score"] > 0
    spinner = tmp_path / "spinner.py"
    spinner.write_text("def schedule(instance):\n    while True:\n        pass\n")
    m = ev.evaluate_stage1(str(spinner))
    assert m["combined_score"] == 0.0 and "CPU limit" in m.get("error", "")
