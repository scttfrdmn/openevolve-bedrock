# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""examples/covering (#153): the exact covering check, the guard, the CPU limit and the configs, offline."""
import dataclasses
import importlib.util
import itertools
import subprocess
from pathlib import Path

import pytest
import yaml

EX = Path(__file__).resolve().parent.parent / "examples" / "covering"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, EX / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ev = _load("covering_evaluator", "evaluator.py")
GREEDY = _load("covering_initial", "initial_program.py").construct(0)


def test_the_parameters_match_the_repository_record():
    assert (ev.V, ev.K, ev.T, ev.RECORD, ev.LOWER) == (18, 7, 4, 126, 111)
    assert len(ev.TSETS) == 3060


def test_the_greedy_initial_is_a_valid_174_block_covering():
    assert ev.check_cover(GREEDY)[:2] == (174, None)


def test_the_check_counts_every_uncovered_4_subset():
    """Dropping a block uncovers exactly the 4-subsets no other block covers."""
    rest = GREEDY[1:]
    covered = {s for b in rest for s in itertools.combinations(sorted(b), 4)}
    alone = [s for s in itertools.combinations(GREEDY[0], 4) if s not in covered]
    n, why, det = ev.check_cover(rest)
    assert n == 0 and det["missing"] == len(alone) > 0 and "not covered" in why


@pytest.mark.parametrize("blocks, why", [
    ([], "no blocks"),
    ("not a list", "list of blocks"),
    (GREEDY[:-1] + [GREEDY[-1][:6]], "not a list of 7"),
    (GREEDY + [[0, 0, 1, 2, 3, 4, 5]], "repeats a point"),
    ([[p + 1 for p in b] for b in GREEDY], "outside 0..17"),
    ([[-1, 0, 1, 2, 3, 4, 5]], "outside 0..17"),
    ([[float(p) for p in b] for b in GREEDY], "non-integer"),
    ([[True, 2, 3, 4, 5, 6, 7]], "non-integer"),
    ([[0, 1, 2, 3, 4, 5, 6]] * 1001, "more than the 1000"),
])
def test_invalid_coverings_score_zero_with_a_reason(blocks, why):
    n, reason, _ = ev.check_cover(blocks)
    assert n == 0 and why in reason


@pytest.mark.parametrize("code, why", [
    ("import os\ndef construct(seed):\n    return []\n", "import of 'os'"),
    ("import numpy\ndef construct(seed):\n    return []\n", "import of 'numpy'"),
    ("def construct(seed):\n    return eval('[]')\n", "'eval'"),
    ("def construct(seed):\n    return construct.__globals__\n", "'__globals__'"),
    ("def cover(seed):\n    return []\n", "no construct"),
    ("import time\ndef construct(seed):\n    time.sleep(1)\n    return []\n", "sleep"),
    ("from time import sleep\ndef construct(seed):\n    return []\n", "sleep"),
])
def test_guard(code, why):
    assert why in ev.check_source(code)


def test_initial_program_scores_126_of_174_and_heldout_matches():
    m = ev.evaluate(str(EX / "initial_program.py"))
    assert m["combined_score"] == pytest.approx(126 / 174) and m["invalid"] == 0
    assert (m["blocks_min"], m["blocks_max"]) == (174, 174)
    assert ev.evaluate_heldout(str(EX / "initial_program.py"), seed=2)["combined_score"] == m["combined_score"]


def test_blocks_may_be_any_iterable_of_7_ints(tmp_path):
    p = tmp_path / "c.py"
    p.write_text((EX / "initial_program.py").read_text() +
                 "\n\n_plain = construct\n\n\ndef construct(seed):\n    return [frozenset(b) for b in _plain(seed)]\n")
    assert ev.evaluate(str(p))["combined_score"] == pytest.approx(126 / 174)


def test_limit_is_cpu_time_and_cannot_be_swallowed(tmp_path, monkeypatch):
    monkeypatch.setenv("COVERING_EVAL_TIME_S", "0.5")
    spinner = tmp_path / "spinner.py"
    spinner.write_text("def construct(seed):\n    while True:\n        try:\n            sum(range(10 ** 6))\n"
                       "        except BaseException:\n            pass\n")
    m = ev.evaluate(str(spinner))
    assert m["combined_score"] == 0.0 and "CPU limit" in m["error"] and "evaluator_failed" not in m


def test_a_worker_past_its_wall_backstop_is_the_evaluator_s_failure(monkeypatch):
    def slow(*a, **k):
        raise subprocess.TimeoutExpired(a[0], k.get("timeout"))
    monkeypatch.setattr(ev.subprocess, "run", slow)
    m = ev.evaluate(str(EX / "initial_program.py"))
    assert m["evaluator_failed"] == 1.0 and m["combined_score"] == 0.0 and "backstop" in m["error"]


def test_a_seed_dependent_covering_scores_per_seed(tmp_path):
    p = tmp_path / "c.py"
    p.write_text((EX / "initial_program.py").read_text() +
                 "\n\n_plain = construct\n\n\ndef construct(seed):\n    b = _plain(seed)\n"
                 "    return b if seed % 2 else b[:-1]\n")
    m = ev.evaluate(str(p))
    assert m["combined_score"] == pytest.approx(126 / 174 / 2) and m["invalid"] == 1 and m["missing"] > 0


def test_every_planted_defect_and_null_scores_zero():
    for f in sorted((EX / "selftest").glob("*.py")):
        if f.name == "spin.py":
            continue                                       # covered above at 0.5 s
        m = ev.evaluate(str(f))
        assert m["combined_score"] == 0.0 and m.get("evaluator_failed", 0) < 1, f.name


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
    for fact in ("construct(seed)", "7 distinct Python ints from", "0..17", "4-element subset", "3060",
                 "126 / (number of blocks)", "111", "1000 blocks", "20 s of CPU time", "time.sleep", "```python"):
        assert fact in msg, fact
