# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""oe-bedrock nulls (#42): seed null and compute-matched bar, and the verdicts verify and compare give."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from openevolve_bedrock import nulls, verify
from openevolve_bedrock.standin import problem as p

STANDIN = Path(p.__file__).parent

FAKE = '''
NOISE = {0: 0.004, 1: -0.003, 2: 0.001, 3: -0.002}       # known noise, by seed mod 4


def _value(path):
    return float(open(path).read().split("VALUE =")[1].split()[0])


def evaluate_heldout(path, seed):
    return {"combined_score": _value(path) + NOISE[seed % 4], "cpu_ratio": 1.0}


def evaluate_bar(path, seed, k):                          # best-of-k gains 0.01 per extra run
    return {"combined_score": _value(path) + 0.01 * (k - 1) + NOISE[seed % 4], "cpu_ratio": float(k)}
'''


@pytest.fixture
def fake(tmp_path):
    (tmp_path / "ev.py").write_text(FAKE)
    (tmp_path / "init.py").write_text("VALUE = 1.0\n")
    return tmp_path


def test_null_is_the_spread_of_seed_shifted_replicates_and_the_bar_comes_from_the_hook(fake):
    n = nulls.run(str(fake / "init.py"), str(fake / "ev.py"), seeds=[0, 1, 2, 3], replicates=3, bar_k=[2, 3])
    # shifted seeds 1000, 2000, 3000 are all 0 mod 4: every replicate has the same noise here
    assert n["null_source"].startswith("evaluate_heldout") and n["null_range"] == pytest.approx([1.0, 1.0])
    assert sum(n["bars"]["2"]["scores"]) / 4 == pytest.approx(1.01) and n["bars"]["3"]["metrics"]["cpu_ratio"] == 3


def test_verdicts_are_paired_by_seed(fake):
    n = nulls.run(str(fake / "init.py"), str(fake / "ev.py"), seeds=[0, 1, 2, 3], replicates=2, bar_k=[2])
    noise = [0.004, -0.003, 0.001, -0.002]
    big = nulls.judge(n, [0, 1, 2, 3], [1.05 + e for e in noise])
    assert big["above_null"] and big["bars"]["2"]["verdict"] == "above"
    # 0.005 above the initial and 0.005 below the bar at every seed: the pairing removes the noise
    small = nulls.judge(n, [0, 1, 2, 3], [1.005 + e for e in noise])
    assert small["above_null"] and small["bars"]["2"]["verdict"] == "below"
    assert small["bars"]["2"]["diff"] == pytest.approx(-0.005)
    flat = nulls.judge(n, [0, 1, 2, 3], [1.0 + e for e in noise])
    assert flat["above_null"] is False
    noisy = nulls.judge(n, [0, 1, 2, 3], [1.03, 1.0, 1.02, 0.99])           # mean 1.01, spread 0.018
    assert noisy["bars"]["2"]["verdict"] == "inside"
    with pytest.raises(ValueError, match="seeds"):
        nulls.judge(n, [0, 1], [1.0, 1.0])


def test_verify_table_marks_null_and_bar(fake):
    n = nulls.run(str(fake / "init.py"), str(fake / "ev.py"), seeds=[0, 1], replicates=2, bar_k=[2])
    win = verify.Verified("win", 1.1, heldout=[1.054, 1.047], outcomes=["scored"] * 2, errors=["", ""])
    bad = verify.Verified("bad", 1.1, heldout=[0.0, 0.0], outcomes=["candidate_failed"] * 2, errors=["x", "x"])
    t = verify.table([win, bad], n, [0, 1])
    assert "vs best-of-2" in t.splitlines()[0]
    assert "above (+0.0400)" in t and "REJECTED" in t


def test_nulls_cli_on_the_standin_without_a_bar_hook(tmp_path):
    out = tmp_path / "nulls.json"
    r = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "nulls", str(STANDIN / "initial_program.py"),
                        str(STANDIN / "evaluator.py"), "--seeds", "0,1", "--replicates", "3", "--out", str(out)],
                       capture_output=True, text=True, env={**os.environ}, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    n = json.loads(out.read_text())
    lo, hi = n["null_range"]
    assert 0.9 < lo <= hi < 1.1 and len(n["null_means"]) == 4 and n["bars"] == {}   # initial + 3 replicates
    assert "no evaluate_bar hook" in r.stdout


def test_the_initial_program_is_never_above_its_own_null(tmp_path):
    # scored relative to the initial at the same seeds: the initial is exactly 1, shifted replicates lower
    (tmp_path / "ev.py").write_text('''
def evaluate_heldout(path, seed):
    return {"combined_score": 1.0 if seed < 1000 else 0.99}
''')
    (tmp_path / "init.py").write_text("x = 1\n")
    n = nulls.run(str(tmp_path / "init.py"), str(tmp_path / "ev.py"), seeds=[0, 1], replicates=2, bar_k=[])
    assert n["null_range"] == pytest.approx([0.99, 1.0])
    assert nulls.judge(n, [0, 1], [1.0, 1.0])["above_null"] is False
