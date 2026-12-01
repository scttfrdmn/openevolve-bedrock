# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""oe-bedrock remeasure (#105): every winner and the initial program, fresh, in one interleaved batch."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from openevolve_bedrock import remeasure
from openevolve_bedrock.standin import problem as p

STANDIN = Path(p.__file__).parent


def test_welch_difference_and_interval():
    d, ci = remeasure.welch([3.04, 3.01, 3.02], [3.01, 2.94, 3.04])     # #34's re-timed means
    assert d == pytest.approx(0.0267, abs=1e-3) and ci[0] < 0 < ci[1]   # a tie
    d, ci = remeasure.welch([0.96, 1.0, 0.93], [0.65, 0.66, 0.63])      # #43's L2-12
    assert ci[0] > 0.2
    assert remeasure.welch([1.0], [1.0, 2.0]) == (pytest.approx(-0.5), None)


def test_remeasure_a_compare_run_on_the_standin(tmp_path):
    (tmp_path / "arms.yaml").write_text(f"""initial: {STANDIN / 'initial_program.py'}
evaluator: {STANDIN / 'evaluator.py'}
config: {STANDIN / 'config.yaml'}
iterations: 10
seeds: [0, 1]
arms:
  evolve: {{}}
  best_of_n: {{kind: bestofn}}
""")
    env = {**os.environ}
    r = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "compare", str(tmp_path / "arms.yaml"),
                        "--out", str(tmp_path / "out")], capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert json.loads((tmp_path / "out" / "results.json").read_text())["spec"]["evaluator"].endswith("evaluator.py")
    r = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "remeasure", str(tmp_path / "out"),
                        "--seeds", "0,1,2", "--repeats", "2"], capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads((tmp_path / "out" / "remeasure.json").read_text())
    assert out["jobs"] == 5 * 3 * 2 and out["heldout_hook"]                      # initial + 4 winners
    assert set(out["programs"]) == {"initial", "evolve/s0", "evolve/s1", "best_of_n/s0", "best_of_n/s1"}
    assert all(len(v["per_seed"]) == 3 for v in out["programs"].values())
    assert set(out["arms"]) == {"evolve", "best_of_n"} and all(a["runs"] == 2 for a in out["arms"].values())
    assert "best_of_n - evolve" in out["pairs"] and "interleaved" in r.stdout
