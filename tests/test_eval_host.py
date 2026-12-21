# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""SYMREG_HOST / COVERING_HOST / MAXCUT_HOST (#153): the worker runs on another host over ssh.

Offline: a fake ``ssh`` on PATH runs the remote command here, so the whole path (shipping the
worker and inputs over stdin, the host's ``python3 -I``, the output back on stdout) is exercised.
"""
import importlib.util
import os
import shutil
import stat
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
CASES = [("symreg", "SYMREG_HOST", "SYMREG_EVAL_TIME_S"), ("covering", "COVERING_HOST", "COVERING_EVAL_TIME_S"),
         ("maxcut", "MAXCUT_HOST", "MAXCUT_CALL_TIME_S")]
SPIN = {"symreg": "def f(x1, x2, x3):\n", "covering": "def construct(seed):\n", "maxcut": "def solve(n, edges, seed):\n"}


def _ev(ex):
    spec = importlib.util.spec_from_file_location(f"{ex}_evaluator_host", EXAMPLES / ex / "evaluator.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _exe(path: Path, text: str):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def fake_host(tmp_path, monkeypatch):
    """PATH with an ``ssh`` that drops its options and host and runs the command here."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    _exe(bin_ / "ssh", '#!/bin/sh\nwhile [ "$1" = "-o" ]; do shift 2; done\nshift\n'
                       'if [ -n "$FAKE_SSH_RC" ]; then cat >/dev/null; exit "$FAKE_SSH_RC"; fi\nexec sh -c "$1"\n')
    (bin_ / "python3").symlink_to(sys.executable)
    if shutil.which("timeout") is None:                   # macOS has no GNU timeout
        _exe(bin_ / "timeout", '#!/bin/sh\nshift 3\nexec "$@"\n')
    monkeypatch.setenv("PATH", f"{bin_}{os.pathsep}{os.environ['PATH']}")
    return bin_


@pytest.mark.parametrize("ex, var, _", CASES)
def test_remote_scores_match_local(ex, var, _, fake_host, monkeypatch):
    ev = _ev(ex)
    init = str(EXAMPLES / ex / "initial_program.py")
    local = ev.evaluate(init)
    monkeypatch.setenv(var, "fakehost")
    remote = ev.evaluate(init)
    assert remote["combined_score"] == pytest.approx(local["combined_score"]) and local["combined_score"] > 0
    assert remote.get("evaluator_failed", 0) == 0


@pytest.mark.parametrize("ex, var, limit_var", CASES)
def test_remote_cpu_limit_is_the_candidate_s_failure(ex, var, limit_var, fake_host, tmp_path, monkeypatch):
    p = tmp_path / "spin.py"
    p.write_text(SPIN[ex] + "    while True:\n        try:\n            sum(range(10 ** 6))\n"
                 "        except BaseException:\n            pass\n")
    monkeypatch.setenv(var, "fakehost")
    monkeypatch.setenv(limit_var, "0.5")
    m = _ev(ex).evaluate(str(p))
    assert m["combined_score"] == 0.0 and "CPU limit" in m["error"] and m.get("evaluator_failed", 0) == 0


@pytest.mark.parametrize("rc, why", [("255", "no result"), ("124", "backstop")])
@pytest.mark.parametrize("ex, var, _", CASES)
def test_a_failed_host_is_the_evaluator_s_failure(ex, var, _, rc, why, fake_host, monkeypatch):
    monkeypatch.setenv(var, "fakehost")
    monkeypatch.setenv("FAKE_SSH_RC", rc)
    m = _ev(ex).evaluate(str(EXAMPLES / ex / "initial_program.py"))
    assert m["evaluator_failed"] == 1.0 and m["combined_score"] == 0.0 and why in m["error"]
