# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""examples/kissing (#97): the exact check, the guard, the CPU limit and the configs, offline."""
import dataclasses
import json
import subprocess
import sys
import importlib.util
from pathlib import Path

import pytest
import yaml

EX = Path(__file__).resolve().parent.parent / "examples" / "kissing"


def _ev():
    spec = importlib.util.spec_from_file_location("kissing_evaluator", EX / "evaluator.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ev = _ev()


def _roots():
    out = []
    for i in range(11):
        for j in range(i + 1, 11):
            for a in (1, -1):
                for b in (1, -1):
                    v = [0] * 11
                    v[i], v[j] = a, b
                    out.append(v)
    return out


def test_d11_roots_are_a_valid_220():
    assert ev.check_set(_roots())[:2] == (220, None)


@pytest.mark.parametrize("vectors, why", [
    ([], "empty"),
    (_roots() + [[0] * 11], "zero vector"),
    (_roots() + [_roots()[5]], "closer than the largest norm"),
    (_roots() + [[1, 1, 1] + [0] * 8], "closer than the largest norm"),
    ([[0.5] * 11], "non-integer"),
    ([[True] + [False] * 10], "non-integer"),
    ([[1] * 10], "11 coordinates"),
    ([[2 ** 40] + [0] * 10], "2^31"),
    ([[1] + [0] * 10] * 869, "upper bound 868"),
    ("not a list", "list of vectors"),
])
def test_invalid_sets_score_zero_with_a_reason(vectors, why):
    n, reason, _ = ev.check_set(vectors)
    assert n == 0 and why in reason


def test_the_check_is_the_kissing_condition_on_mixed_norms():
    """|x - y|^2 >= max |z|^2, not min: two norms are fine as long as every gap clears the larger."""
    a, b = [2] + [0] * 10, [0, 1, 1, 1, 1] + [0] * 6          # |a|^2 = 4, |b|^2 = 4, |a - b|^2 = 8
    assert ev.check_set([a, b])[:2] == (2, None)
    c = [1, 1] + [0] * 9                                       # |a - c|^2 = 2 < 4
    assert ev.check_set([a, c])[0] == 0


@pytest.mark.parametrize("code, why", [
    ("import os\ndef construct(seed):\n    return []\n", "import of 'os'"),
    ("import numpy\ndef construct(seed):\n    return []\n", "import of 'numpy'"),
    ("def construct(seed):\n    return eval('[]')\n", "'eval'"),
    ("def build(seed):\n    return []\n", "no construct"),
    ("import time\ndef construct(seed):\n    time.sleep(1)\n    return []\n", "sleep"),
    ("from time import sleep\ndef construct(seed):\n    return []\n", "sleep"),
])
def test_guard(code, why):
    assert why in ev.check_source(code)


def test_initial_program_scores_22_of_593_and_heldout_matches():
    m = ev.evaluate(str(EX / "initial_program.py"))
    assert m["combined_score"] == pytest.approx(22 / 593) and m["invalid"] == 0
    assert ev.evaluate_heldout(str(EX / "initial_program.py"), seed=2)["combined_score"] == m["combined_score"]


def test_limit_is_cpu_time_and_cannot_be_swallowed(tmp_path, monkeypatch):
    monkeypatch.setenv("KISSING_EVAL_TIME_S", "0.5")
    sleeper = tmp_path / "sleeper.py"                          # the guard bans sleep; the worker alone
    sleeper.write_text("import time\n" + (EX / "initial_program.py").read_text().replace(
        "    out = []", "    time.sleep(1.0)\n    out = []", 1))
    out = tmp_path / "0.json"
    subprocess.run([sys.executable, "-I", str(EX / "worker.py"), str(sleeper), str(out), "0.5", "0"], check=True)
    assert len(json.loads(out.read_text())["vectors"]) == 22
    spinner = tmp_path / "spinner.py"
    spinner.write_text("def construct(seed):\n    while True:\n        try:\n            sum(range(10 ** 6))\n"
                       "        except BaseException:\n            pass\n")
    m = ev.evaluate(str(spinner))
    assert m["combined_score"] == 0.0 and "CPU limit" in m["error"]


def test_a_worker_past_its_wall_backstop_is_the_evaluator_s_failure(monkeypatch):
    def slow(*a, **k):
        raise subprocess.TimeoutExpired(a[0], k.get("timeout"))
    monkeypatch.setattr(ev.subprocess, "run", slow)
    m = ev.evaluate(str(EX / "initial_program.py"))
    assert m["evaluator_failed"] == 1.0 and m["combined_score"] == 0.0 and "backstop" in m["error"]


def test_a_seed_dependent_set_scores_per_seed(tmp_path):
    p = tmp_path / "c.py"
    p.write_text("def construct(seed):\n    return [[1] + [0] * 10] if seed % 2 else [[1] + [0] * 10, [-1] + [0] * 10]\n")
    m = ev.evaluate(str(p))
    assert m["combined_score"] == pytest.approx(1.5 / 593) and (m["size_min"], m["size_max"]) == (1, 2)


def _unknown_keys(d: dict, obj, where="") -> list:
    from openevolve.config import LLMModelConfig
    names, bad = {f.name for f in dataclasses.fields(obj)}, []
    for k, v in d.items():
        if k not in names:
            bad.append(where + k)
            continue
        cur = getattr(obj, k, None)
        if isinstance(v, dict) and dataclasses.is_dataclass(cur):
            bad += _unknown_keys(v, cur, f"{where}{k}.")
        elif k in ("models", "evaluator_models"):
            for i, item in enumerate(v):
                bad += _unknown_keys(item, LLMModelConfig, f"{where}{k}[{i}].")
    return bad


@pytest.mark.parametrize("name, model", [("config.yaml", "sonnet"), ("config_haiku.yaml", "haiku")])
def test_configs_load_with_every_key_known_and_describe_the_problem(name, model):
    from openevolve.config import Config, load_config
    raw = yaml.safe_load((EX / name).read_text())
    assert _unknown_keys(raw, Config()) == []
    cfg = load_config(str(EX / name))
    assert [m.name for m in cfg.llm.models] == [f"us.anthropic.claude-{model}-5-5"]
    assert cfg.llm.models[0].provider == "bedrock" and cfg.evaluator.cascade_evaluation is False
    msg = cfg.prompt.system_message
    for fact in ("construct(seed)", "11 Python ints", "|x - y|^2 >= max over z in C of |z|^2", "/ 593",
                 "868", "20 s of CPU time", "2^31", "```python"):
        assert fact in msg, fact


# --- #135: the disguised problem ------------------------------------------------------------------

def _tr():
    spec = importlib.util.spec_from_file_location("kissing_transform", EX / "transform.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_transform_is_unimodular_and_small():
    t = _tr()
    T = t.unimodular(1)
    Ti = t.inverse(T)
    eye = [[int(i == j) for j in range(11)] for i in range(11)]
    assert [[sum(T[i][k] * Ti[k][j] for k in range(11)) for j in range(11)] for i in range(11)] == eye
    assert max(abs(v) for r in T for v in r) <= 3 and T != eye and t.unimodular(1) == T


def test_disguised_check_is_the_kissing_check_on_ty(monkeypatch):
    t = _tr()
    T, Ti = t.unimodular(1), t.inverse(t.unimodular(1))
    mapped = [t.apply(Ti, r) for r in _roots()]                  # y = T^-1 r, so Ty = r
    assert ev.check_set(mapped, T)[:2] == (220, None)
    assert ev.check_set(_roots(), T)[0] == 0                     # the plain construction fails as written
    assert ev.check_set(mapped)[0] == 0                          # and the mapped one fails the plain check
    monkeypatch.setenv("KISSING_TRANSFORM", "1")
    m = ev.evaluate(str(EX / "initial_program_disguised.py"))
    assert m["combined_score"] == pytest.approx(2 / 593) and m["invalid"] == 0


def test_the_disguised_initial_program_carries_nothing_of_t_inverse():
    # +-T^-1 e_i leaked a Q-orthonormal frame, and Sonnet built the plain construction on it (#135).
    t = _tr()
    G = t.gram(t.unimodular(1))
    src = (EX / "initial_program_disguised.py").read_text()
    ns = {}
    exec(compile(src, "init", "exec"), ns)
    vecs = ns["construct"](0)
    assert vecs == [[1] + [0] * 10, [-1] + [0] * 10]
    assert all(sum(v[i] * G[i][j] * v[j] for i in range(11) for j in range(11)) == G[0][0] > 1 for v in vecs)


@pytest.mark.parametrize("name, model", [("config_disguised.yaml", "sonnet"), ("config_disguised_haiku.yaml", "haiku")])
def test_disguised_configs_state_g_and_not_the_problem(name, model):
    from openevolve.config import Config, load_config
    raw = yaml.safe_load((EX / name).read_text())
    assert _unknown_keys(raw, Config()) == []
    cfg = load_config(str(EX / name))
    assert [m.name for m in cfg.llm.models] == [f"us.anthropic.claude-{model}-5-5"]
    msg = cfg.prompt.system_message
    t = _tr()
    for row in t.gram(t.unimodular(1)):
        assert "[" + ", ".join(f"{v:3d}" for v in row) + "]" in msg
    for word in ("kissing", "593", "sphere", "lattice", "root", "E8", "Leech", "|x|"):
        assert word.lower() not in msg.lower(), word
    assert "Q(y - y') >= max over z in C of Q(z)" in msg and "868" in msg
