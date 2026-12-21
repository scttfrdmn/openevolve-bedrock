# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""examples/maxcut (#153): the instances, the stored best-known cuts, the score, the guard, the CPU
limit and the configs, offline."""
import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

EX = Path(__file__).resolve().parent.parent / "examples" / "maxcut"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, EX / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P = _load("maxcut_problem_t", "problem.py")
ev = _load("maxcut_evaluator_t", "evaluator.py")
BK = json.loads((EX / "best_known.json").read_text())


def test_instances_are_seeded_simple_3_regular_and_signed():
    n, e = P.instance(0, 0)
    assert (n, e) == P.instance(0, 0) and e != P.instance(0, 1)[1] and e != P.instance(1000, 0)[1]
    assert n == 400 and len(e) == 600 and len({(u, v) for u, v, _ in e}) == 600
    deg = [0] * n
    for u, v, w in e:
        assert u < v and w in (1, -1)
        deg[u] += 1
        deg[v] += 1
    assert set(deg) == {3}


def test_every_stored_best_known_cut_is_achieved_by_its_assignment():
    assert set(BK["instances"]) == {str(s) for s in P.SEEDS}
    for s, rows in BK["instances"].items():
        assert len(rows) == P.K
        for i, r in enumerate(rows):
            _, edges = P.instance(int(s), i)
            assert P.cut_value(edges, P.from_hex(r["x"])) == r["cut"] > 0
            assert r["cut"] == max(r["sa"], r["cpsat"]) and r["cut"] <= r["cpsat_bound"]


def test_hex_round_trip():
    x = [1, 0, 0, 1, 1] + [0] * 395
    assert P.from_hex(P.to_hex(x)) == x


def test_greedy_initial_scores_and_heldout_uses_other_graphs():
    r = ev.evaluate(str(EX / "initial_program.py"))
    h = ev.evaluate_heldout(str(EX / "initial_program.py"), 0)
    assert 0.5 < r["combined_score"] < 0.98 and r["invalid"] == 0
    assert 0.5 < h["combined_score"] < 0.98 and h["combined_score"] != r["combined_score"]


def test_a_short_annealer_scores_near_the_best_known(tmp_path):
    p = tmp_path / "sa.py"
    p.write_text('''import math, random, time
def solve(n, edges, seed):
    t0 = time.process_time()
    rng = random.Random(seed)
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w)); adj[v].append((u, w))
    x = [rng.randrange(2) for _ in range(n)]
    best, cur, bx = None, 0, x[:]
    cur = sum(w for u, v, w in edges if x[u] != x[v]); best = cur
    T = 2.0
    while time.process_time() - t0 < 1.0:
        for v in range(n):
            g = sum(w if x[u] == x[v] else -w for u, w in adj[v])
            if g >= 0 or rng.random() < math.exp(g / T):
                x[v] ^= 1; cur += g
                if cur > best: best, bx = cur, x[:]
        T = max(0.05, T * 0.97)
    return bx
''')
    r = ev.evaluate(str(p))
    assert r["invalid"] == 0 and 0.9 < r["combined_score"] <= 1.0 + 1e-9      # 0.953 on an M-series Mac; CPU-bound


def test_all_zeros_scores_zero_and_a_cut_above_best_known_scores_above_one(monkeypatch, tmp_path):
    z = ev.evaluate(str(EX / "selftest" / "null_zeros.py"))
    assert z["combined_score"] == 0.0
    real = ev.best_known()
    monkeypatch.setattr(ev, "best_known", lambda: {s: [c - 10 for c in v] for s, v in real.items()})
    p = tmp_path / "bk.py"
    rows = {int(s): [r["x"] for r in v] for s, v in BK["instances"].items()}
    p.write_text("SOL = " + repr(rows) + "\nK = {}\n"
                 "def solve(n, edges, seed):\n"
                 "    k = K.get(seed, 0); K[seed] = k + 1\n"
                 "    h = int(SOL[seed][k], 16)\n"
                 "    return [(h >> i) & 1 for i in range(n)]\n")
    assert ev.evaluate(str(p))["combined_score"] > 1.0


@pytest.mark.parametrize("code, why", [
    ("import os\ndef solve(n, edges, seed):\n    return [0] * n\n", "import of 'os'"),
    ("import time\ndef solve(n, edges, seed):\n    time.sleep(1)\n    return [0] * n\n", "time.sleep"),
    ("from time import sleep\ndef solve(n, edges, seed):\n    return [0] * n\n", "time.sleep"),
    ("def solve(n, edges, seed):\n    return solve.__code__\n", "'__code__'"),
    ("def cut(n, edges, seed):\n    return [0] * n\n", "no solve("),
])
def test_guard(code, why):
    assert why in ev.check_source(code)


@pytest.mark.parametrize("body, why", [
    ("return [0] * (n - 1)", "each 0 or 1"),
    ("return [2] * n", "each 0 or 1"),
    ("return [0.0] * n", "each 0 or 1"),
    ("raise ValueError('x')", "ValueError"),
])
def test_bad_assignments_score_zero_with_a_reason(tmp_path, body, why):
    p = tmp_path / "bad.py"
    p.write_text(f"def solve(n, edges, seed):\n    {body}\n")
    r = ev.evaluate(str(p))
    assert r["combined_score"] == 0.0 and r["invalid"] == 2 and why in r["error"]


def test_bools_are_accepted_as_sides(tmp_path):
    p = tmp_path / "b.py"
    p.write_text("def solve(n, edges, seed):\n    return [v % 2 == 1 for v in range(n)]\n")
    assert ev.evaluate(str(p))["invalid"] == 0


def test_the_per_call_limit_is_cpu_time_and_cannot_be_swallowed(tmp_path, monkeypatch):
    monkeypatch.setenv("MAXCUT_CALL_TIME_S", "0.5")
    r = ev.evaluate(str(EX / "selftest" / "spin.py"))
    assert r["combined_score"] == 0.0 and "graph 0: over the 0.5 s CPU limit" in r["error"]


def test_editing_the_edge_list_does_not_change_the_score(tmp_path):
    p = tmp_path / "m.py"
    p.write_text("def solve(n, edges, seed):\n    edges[:] = [(0, 1, 1000)]\n    return [0] + [1] * (n - 1)\n")
    r = ev.evaluate(str(p))
    assert r["combined_score"] < 0.1


def test_a_worker_past_its_wall_backstop_is_the_evaluator_s_failure(monkeypatch):
    import subprocess

    def boom(*a, **k):
        raise subprocess.TimeoutExpired(cmd="worker", timeout=1)
    monkeypatch.setattr(ev.subprocess, "run", boom)
    r = ev.evaluate(str(EX / "initial_program.py"))
    assert r["evaluator_failed"] == 1.0 and "backstop" in r["error"]


def _unknown_keys(raw, obj, where=""):
    from openevolve.config import LLMModelConfig
    bad = []
    fields = {f.name for f in dataclasses.fields(obj)}
    for k, v in raw.items():
        if k not in fields:
            bad.append(where + k)
            continue
        cur = getattr(obj, k)
        if isinstance(v, dict) and dataclasses.is_dataclass(cur):
            bad += _unknown_keys(v, cur, f"{where}{k}.")
        elif k in ("models", "evaluator_models"):
            for i, item in enumerate(v):
                bad += _unknown_keys(item, LLMModelConfig, f"{where}{k}[{i}].")
    return bad


@pytest.mark.parametrize("name, model", [("config.yaml", "sonnet"), ("config_haiku.yaml", "haiku")])
def test_configs_load_with_every_key_known_and_state_the_problem(name, model):
    from openevolve.config import Config, load_config
    raw = yaml.safe_load((EX / name).read_text())
    assert _unknown_keys(raw, Config()) == []
    cfg = load_config(str(EX / name))
    assert [m.name for m in cfg.llm.models] == [f"us.anthropic.claude-{model}-5-5"]
    assert cfg.llm.models[0].provider == "bedrock" and cfg.evaluator.cascade_evaluation is False
    msg = cfg.prompt.system_message
    for fact in ("solve(n, edges, seed)", "n = 400", "3-regular", "+1 or -1", "cut / best-known cut",
                 "2 s of CPU time", "time.sleep", "```python"):
        assert fact in msg, fact
