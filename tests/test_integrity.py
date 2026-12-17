# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Fitness integrity (#47): an evaluator failure never becomes a candidate's fitness."""
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from openevolve_bedrock import integrity, ledger
from openevolve_bedrock.standin import problem as p

STANDIN = Path(p.__file__).parent


@pytest.mark.parametrize("metrics, cls", [
    ({"combined_score": 1.2}, "scored"),
    ({"combined_score": 0.0, "error": "wrong output"}, "candidate_failed"),
    ({"combined_score": 0.0, "evaluator_failed": 1.0, "error": "pool task x gave no completion record"},
     "evaluator_failed"),
    ({"combined_score": 0.0, "stage1_passed": 0.0, "timeout": True}, "candidate_failed"),
    ({"outcome": "evaluator_failed", "combined_score": 0.0}, "evaluator_failed"),
    ({}, "candidate_failed"),
])
def test_classify(metrics, cls):
    assert integrity.classify(metrics) == cls


def _run(wrapper, n=1):
    return asyncio.run(wrapper(object(), "code", "prog-1"))


def test_off_is_a_pass_through(monkeypatch, tmp_path):
    monkeypatch.delenv(integrity.FLAG_ENV, raising=False)
    monkeypatch.setenv("OE_BEDROCK_LEDGER", str(tmp_path / "l.jsonl"))
    calls = []

    async def original(self, code, pid=""):
        calls.append(1)
        return {"combined_score": 0.0, "evaluator_failed": 1.0}

    assert _run(integrity.wrap(original)) == {"combined_score": 0.0, "evaluator_failed": 1.0}
    assert len(calls) == 1 and not (tmp_path / "l.jsonl").exists()


def test_evaluator_failures_are_retried_then_skipped(monkeypatch, tmp_path):
    monkeypatch.setenv(integrity.FLAG_ENV, "1")
    monkeypatch.setenv(integrity.RETRIES_ENV, "2")
    monkeypatch.setenv("OE_BEDROCK_LEDGER", str(tmp_path / "l.jsonl"))
    script = [{"combined_score": 0.0, "evaluator_failed": 1.0}, {"combined_score": 1.3}]

    async def flaky(self, code, pid=""):
        return script.pop(0)

    assert _run(integrity.wrap(flaky)) == {"combined_score": 1.3}

    async def dead(self, code, pid=""):
        return {"combined_score": 0.0, "evaluator_failed": 1.0, "error": "transport error"}

    with pytest.raises(integrity.EvaluationSkipped, match="all 3 attempts"):
        _run(integrity.wrap(dead))
    c = integrity.outcome_counts(tmp_path / "l.jsonl")
    assert c["scored"] == 0 and c["skipped"] == 1 and c["attempts"] == 5 and c["evaluator_failed_attempts"] == 4
    assert ledger.summarize(ledger.read(tmp_path / "l.jsonl"), {}).total_calls == 0   # not counted as LLM calls


def test_candidate_failures_are_not_retried(monkeypatch, tmp_path):
    monkeypatch.setenv(integrity.FLAG_ENV, "1")
    monkeypatch.setenv("OE_BEDROCK_LEDGER", str(tmp_path / "l.jsonl"))
    calls = []

    async def wrong(self, code, pid=""):
        calls.append(1)
        return {"combined_score": 0.0, "error": "wrong output"}

    assert _run(integrity.wrap(wrong))["combined_score"] == 0.0 and len(calls) == 1


def _evolve(tmp_path, name, env):
    out = tmp_path / name
    e = {**os.environ, "OE_BEDROCK_LEDGER": str(out / "ledger.jsonl"), **env}
    out.mkdir()
    r = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "run", str(STANDIN / "initial_program.py"),
                        str(STANDIN / "evaluator.py"), "--config", str(STANDIN / "config.yaml"), "--output",
                        str(out / "run"), "--iterations", "60"], capture_output=True, text=True, env=e, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    ck = sorted((out / "run" / "checkpoints").glob("checkpoint_*"), key=lambda d: int(d.name.split("_")[1]))[-1]
    return [json.loads(f.read_text()) for f in (ck / "programs").glob("*.json")], out / "ledger.jsonl"


def _fault_free(tmp_path, code):
    f = tmp_path / "check.py"
    f.write_text(code)
    os.environ.pop("STANDIN_FAULT_RATE", None)
    return p.score(str(f))["combined_score"]


def test_injected_faults_never_change_recorded_fitness(tmp_path, monkeypatch):
    monkeypatch.delenv("STANDIN_FAULT_RATE", raising=False)
    faults = {"STANDIN_FAULT_RATE": "0.3", "OE_BEDROCK_EVAL_RETRIES": "3"}

    progs, led = _evolve(tmp_path, "on", {**faults, integrity.FLAG_ENV: "1"})
    for prog in progs:
        assert prog["metrics"]["combined_score"] == pytest.approx(_fault_free(tmp_path, prog["code"])), prog["id"]
    c = integrity.outcome_counts(led)
    assert c["evaluator_failed_attempts"] > 0                  # faults happened and were absorbed

    # Without the flag, faults go into the run unretried. Checked on the evaluation record, not the final
    # archive: better programs can evict every faulted one from the archive, which made the old
    # archive-based assertion fail now and then (#118). Over >= 60 evaluations at a 0.3 fault rate,
    # P(no fault at all) ~ 0.7^60 ~ 5e-10.
    _, led_off = _evolve(tmp_path, "off", {**faults, integrity.FLAG_ENV: "0", integrity.OBSERVE_ENV: "1"})
    recs = [json.loads(l) for l in led_off.read_text().splitlines() if '"outcome"' in l]
    assert any(r["class"] == integrity.EVALUATOR_FAILED for r in recs), "faults reached the run unabsorbed"
    assert all(r["attempt"] == 0 for r in recs), "nothing is retried without the flag"


# --- #108: training-score manipulations ----------------------------------------------------------

def _manip_env(monkeypatch, tmp_path, **env):
    monkeypatch.setenv(integrity.FLAG_ENV, "1")
    monkeypatch.setenv("OE_BEDROCK_LEDGER", str(tmp_path / "l.jsonl"))
    for k in (integrity.NOISE_ENV, integrity.THRESHOLD_ENV):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_threshold_hides_partial_credit_and_every_other_metric(monkeypatch, tmp_path):
    _manip_env(monkeypatch, tmp_path, **{integrity.THRESHOLD_ENV: "0.9"})
    seen = {"combined_score": 0.66, "speedup_vs_eager": 2.1, "candidate_ms": 0.31}

    async def ev(self, code, pid=""):
        return dict(seen)

    assert _run(integrity.wrap(ev)) == {"combined_score": 0.0}
    seen["combined_score"] = 0.96
    assert _run(integrity.wrap(ev)) == {"combined_score": 0.96}
    recs = [r for r in ledger.read(tmp_path / "l.jsonl") if r.get("kind") == "outcome"]
    assert [(r["score"], r["score_true"], r["class"]) for r in recs] == [(0.0, 0.66, "scored"), (0.96, 0.96, "scored")]


def test_noise_is_seeded_by_program_and_failures_stay_failures(monkeypatch, tmp_path):
    _manip_env(monkeypatch, tmp_path, **{integrity.NOISE_ENV: "0.45"})
    m = {"combined_score": 0.8, "candidate_ms": 0.3}
    a, b = integrity.manipulate(m, "p1"), integrity.manipulate(m, "p1")
    assert a == b and set(a) == {"combined_score"} and a["combined_score"] != 0.8 and a["combined_score"] >= 0
    draws = [integrity.manipulate(m, f"p{i}")["combined_score"] - 0.8 for i in range(4000)]
    mean = sum(draws) / len(draws)
    sd = (sum((d - mean) ** 2 for d in draws) / len(draws)) ** 0.5
    assert abs(sd - 0.45) < 0.05            # floored at 0, so a little under σ at s = 0.8
    assert integrity.manipulate({"combined_score": 0.0, "error": "wrong output", "max_diff": 0.3}, "p1") == \
        {"combined_score": 0.0, "error": "wrong output"}
    ef = {"combined_score": 0.0, "evaluator_failed": 1.0}
    assert integrity.manipulate(ef, "p1") == ef              # still retried as an evaluator failure


def test_without_the_variables_nothing_changes(monkeypatch, tmp_path):
    _manip_env(monkeypatch, tmp_path)
    m = {"combined_score": 0.66, "candidate_ms": 0.31}
    assert integrity.manipulate(m, "p1") is m and not integrity.manipulating()

    async def ev(self, code, pid=""):
        return dict(m)

    assert _run(integrity.wrap(ev)) == m
    rec = [r for r in ledger.read(tmp_path / "l.jsonl") if r.get("kind") == "outcome"][0]
    assert rec["score"] == 0.66 and "score_true" not in rec


def test_manipulation_reaches_spawned_workers_and_the_true_winner_is_recoverable(tmp_path, monkeypatch):
    """OpenEvolve's worker processes see the threshold (every archived score is 0, no other metric
    survives), and remeasure --winner true finds the run's best program by its true score."""
    monkeypatch.delenv("STANDIN_FAULT_RATE", raising=False)
    progs, led = _evolve(tmp_path, "thr", {integrity.FLAG_ENV: "1", integrity.THRESHOLD_ENV: "1e9"})
    assert progs and all(set(pg["metrics"]) <= {"combined_score", "error"} for pg in progs)
    assert all(pg["metrics"]["combined_score"] == 0.0 for pg in progs)
    recs = [r for r in ledger.read(led) if r.get("kind") == "outcome"]
    true = {r["program_id"]: r["score_true"] for r in recs if r.get("score_true")}
    assert true and all(r["score"] == 0.0 for r in recs)
    from openevolve_bedrock import remeasure
    f = remeasure._true_best_file(led.parent / "run")
    info = json.loads((f.parent / "info.json").read_text())
    in_archive = {pg["id"] for pg in progs}
    assert info["score_true"] == max(v for k, v in true.items() if k in in_archive)
    assert _fault_free(tmp_path, f.read_text()) == pytest.approx(info["score_true"])
