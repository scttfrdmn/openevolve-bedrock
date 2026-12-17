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


def _fake_run(d: Path, kind: str):
    """A run directory in compare's layout: evolution checkpoints every 5, or best-of-N samples."""
    run = d / "run"
    (run / "best").mkdir(parents=True)
    (run / "best" / "best_program.py").write_text("final\n")
    if kind == "evo":
        for k, code in ((5, "at5\n"), (10, "at10\n"), (15, "at15\n")):
            ck = run / "checkpoints" / f"checkpoint_{k}"
            ck.mkdir(parents=True)
            (ck / "best_program.py").write_text(code)
            (ck / "best_program_info.json").write_text("{}")
    else:
        ck = run / "checkpoints" / "checkpoint_15" / "programs"
        ck.mkdir(parents=True)
        rows = [(1, "a", 0.5), (4, "b", 0.0), (7, "c", 0.9), (12, "d", 0.7), (14, "e", 1.2)]
        (run / "samples.jsonl").write_text("".join(json.dumps({"i": i, "id": pid, "metrics": {"combined_score": s}}) + "\n"
                                                   for i, pid, s in rows))
        for _, pid, _ in rows:
            (ck / f"{pid}.json").write_text(json.dumps({"id": pid, "code": f"sample-{pid}\n"}))
    return run


@pytest.mark.parametrize("kind, budget, code", [
    ("evo", 5, "at5\n"), ("evo", 12, "at10\n"), ("evo", 50, "at15\n"), ("evo", 3, None),
    ("bon", 3, "sample-a\n"), ("bon", 10, "sample-c\n"), ("bon", 13, "sample-c\n"), ("bon", 14, "sample-e\n"),
])
def test_budget_winner_is_the_runs_best_within_its_first_b_calls(tmp_path, kind, budget, code):
    run = _fake_run(tmp_path / "s0", kind)
    f = remeasure._budget_best_file(run, budget)
    assert (f.read_text() if f else None) == code
    if f:
        assert f.parent.name == f"budget_{budget}"


def test_remeasure_at_budgets_on_the_standin(tmp_path):
    (tmp_path / "arms.yaml").write_text(f"""initial: {STANDIN / 'initial_program.py'}
evaluator: {STANDIN / 'evaluator.py'}
config: {STANDIN / 'config.yaml'}
iterations: 10
seeds: [0]
arms:
  evolve: {{}}
  best_of_n: {{kind: bestofn}}
""")
    r = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "compare", str(tmp_path / "arms.yaml"),
                        "--out", str(tmp_path / "out")], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    r = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "remeasure", str(tmp_path / "out"),
                        "--seeds", "0,1", "--budget", "5,10"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads((tmp_path / "out" / "remeasure_budgets.json").read_text())
    assert set(out["arms"]) <= {"evolve@5", "evolve@10", "best_of_n@5", "best_of_n@10"} and "evolve@10" in out["arms"]
    assert all(k.split(" - ")[0].split("@")[1] == k.split(" - ")[1].split("@")[1] for k in out["pairs"])
    assert out["jobs"] <= (1 + 4) * 2                         # duplicates across budgets are scored once
    assert not (tmp_path / "out" / "remeasure.json").exists()
