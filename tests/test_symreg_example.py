# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""examples/symreg (#153): the generator and its filters, the score, the guard, the CPU limit, the
generated files and the configs, offline."""
import dataclasses
import importlib.util
import math
from pathlib import Path

import pytest
import yaml

EX = Path(__file__).resolve().parent.parent / "examples" / "symreg"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, EX / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P = _load("symreg_problem_t", "problem.py")
ev = _load("symreg_evaluator_t", "evaluator.py")
mk = _load("symreg_make_t", "make_files.py")


def test_the_problem_is_the_first_seed_that_passes_the_filters():
    s = P.problem_seed()
    assert s == 15 and P.accept(s)[0] and not any(P.accept(k)[0] for k in range(s))


def test_the_formula_is_fixed_by_the_seed_and_uses_every_variable():
    a, terms = P.formula(15)
    assert a == P.formula(15)[0] and a != P.formula(16)[0]
    assert {v for _, fs in terms for _, v in fs} == {0, 1, 2}


def test_points_are_seeded_and_the_evaluation_box_is_wider_than_the_shown_one():
    sh = P.shown(15)
    assert len(sh) == P.N_SHOWN and all(1.0 <= c <= 3.0 for x, _ in sh for c in x)
    e0, e1, h = P.eval_points(15, 0), P.eval_points(15, 1), P.eval_points(15, 1000)
    assert e0 == P.eval_points(15, 0) and e0 != e1 and e0 != h and len(e0) == P.N_EVAL
    assert all(0.5 <= c <= 4.0 for x in e0 for c in x)
    outside = sum(any(c < 1 or c > 3 for c in x) for x in e0) / len(e0)
    assert 0.75 < outside < 0.87                       # 1 - (2/3.5)^3 = 0.81


def test_nmse_score_is_one_for_the_truth_and_zero_for_any_constant():
    y = [1.0, 2.0, 4.0, -1.0]
    assert P.nmse_score(y, y) == 1.0
    assert P.nmse_score([sum(y) / 4] * 4, y) == 0.0 and P.nmse_score([10.0] * 4, y) == 0.0
    assert 0 < P.nmse_score([1.1, 2.0, 3.9, -1.0], y) < 1


def test_the_reference_scores_one_and_the_initial_fit_about_0_38(tmp_path):
    ref = ev.evaluate(str(EX / "selftest" / "reference.py"))
    assert ref["combined_score"] == pytest.approx(1.0, abs=1e-12) and ref["invalid"] == 0
    ini = ev.evaluate(str(EX / "initial_program.py"))
    assert 0.3 < ini["combined_score"] < 0.45
    held = ev.evaluate_heldout(str(EX / "initial_program.py"), 0)
    assert held["combined_score"] != ini["combined_score"] and 0.3 < held["combined_score"] < 0.45


def test_an_equivalent_form_of_the_formula_scores_one(tmp_path):
    p = tmp_path / "eq.py"
    p.write_text("import math\n\ndef f(x1, x2, x3):\n"
                 "    return 0.75 * (math.sin(3*x3) + math.sin(x3)) - 3 * math.sin(x2) - 4 * math.sin(x1) * math.cos(x1)\n")
    assert ev.evaluate(str(p))["combined_score"] == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("code, why", [
    ("import os\ndef f(x1, x2, x3):\n    return 1.0\n", "import of 'os'"),
    ("def f(x1, x2, x3):\n    return open('x').read()\n", "'open'"),
    ("def f(x1, x2, x3):\n    return f.__code__\n", "'__code__'"),
    ("def g(x1, x2, x3):\n    return 1.0\n", "no f(x1, x2, x3)"),
    ("def f(x1, x2, x3:\n", "syntax error"),
])
def test_guard(code, why):
    assert why in ev.check_source(code)


@pytest.mark.parametrize("body, why", [
    ("return float('nan')", "nan"),
    ("return True", "bool"),
    ("return (x1 - 5) ** 0.5", "complex"),
    ("return '1'", "str"),
    ("return 1.0 / (x1 - x1)", "ZeroDivisionError"),
])
def test_a_bad_value_anywhere_scores_zero_with_a_reason(tmp_path, body, why):
    p = tmp_path / "bad.py"
    p.write_text(f"def f(x1, x2, x3):\n    {body}\n")
    r = ev.evaluate(str(p))
    assert r["combined_score"] == 0.0 and r["invalid"] == 2 and why in r["error"]


def test_the_limit_is_cpu_time_and_cannot_be_swallowed(tmp_path, monkeypatch):
    monkeypatch.setenv("SYMREG_EVAL_TIME_S", "1")
    p = tmp_path / "spin.py"
    p.write_text("def f(x1, x2, x3):\n    while True:\n        try:\n            pass\n"
                 "        except BaseException:\n            pass\n")
    r = ev.evaluate(str(p))
    assert r["combined_score"] == 0.0 and "CPU limit" in r["error"]


def test_a_worker_past_its_wall_backstop_is_the_evaluator_s_failure(monkeypatch):
    import subprocess

    def boom(*a, **k):
        raise subprocess.TimeoutExpired(cmd="worker", timeout=1)
    monkeypatch.setattr(ev.subprocess, "run", boom)
    r = ev.evaluate(str(EX / "initial_program.py"))
    assert r["evaluator_failed"] == 1.0 and "backstop" in r["error"]


def test_symreg_problem_overrides_the_seed(monkeypatch):
    monkeypatch.setenv("SYMREG_PROBLEM", "16")
    assert ev.evaluate(str(EX / "selftest" / "reference.py"))["combined_score"] < 1.0


def test_generated_files_match_make_files():
    for name, text in mk.files().items():
        assert (EX / name).read_text() == text, f"{name} is stale: run python examples/symreg/make_files.py"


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
def test_configs_load_with_every_key_known_and_state_the_score_and_the_data(name, model):
    from openevolve.config import Config, load_config
    raw = yaml.safe_load((EX / name).read_text())
    assert _unknown_keys(raw, Config()) == []
    cfg = load_config(str(EX / name))
    assert [m.name for m in cfg.llm.models] == [f"us.anthropic.claude-{model}-5-5"]
    assert cfg.llm.models[0].provider == "bedrock" and cfg.evaluator.cascade_evaluation is False
    msg = cfg.prompt.system_message
    for fact in ("f(x1, x2, x3)", "[0.5, 4]^3", "[1, 3]^3", "max(0, 1 - NMSE)", "2000 points", "10 s of CPU",
                 "```python"):
        assert fact in msg, fact
    rows = [ln.split() for ln in msg.splitlines() if ln.strip() and ln.strip()[0] in "0123456789-"
            and len(ln.split()) == 4]
    assert len(rows) == P.N_SHOWN
    for (x, y), row in zip(P.shown(15), rows):
        assert [float(v) for v in row] == pytest.approx(x + [y], abs=5e-7)
    assert "math." not in msg.split("The data, 64 points")[1] and P.formula(15)[0] not in msg


def test_the_shown_data_are_finite_and_vary():
    ys = [y for _, y in P.shown(15)]
    assert all(math.isfinite(y) for y in ys) and max(ys) - min(ys) > 1
