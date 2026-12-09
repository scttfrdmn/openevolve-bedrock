# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""oe-bedrock compare (#53): arms at equal budget, one table, duplicate and repeat-failure rates."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from openevolve_bedrock import compare, integrity
from openevolve_bedrock.standin import problem as p

STANDIN = Path(p.__file__).parent


def test_run_stats_counts_duplicates_and_repeated_failures():
    recs = [
        {"kind": "outcome", "attempt": 0, "code_hash": "a", "class": "scored", "error": ""},
        {"kind": "outcome", "attempt": 0, "code_hash": "a", "class": "scored", "error": ""},          # duplicate
        {"kind": "outcome", "attempt": 0, "code_hash": "b", "class": "candidate_failed",
         "error": "wrong output on length 5 (max abs error 0.213)"},
        {"kind": "outcome", "attempt": 0, "code_hash": "c", "class": "candidate_failed",
         "error": "wrong output on length 37 (max abs error 0.8)"},                                    # same, digits aside
        {"kind": "outcome", "attempt": 1, "code_hash": "c", "class": "scored", "error": ""},           # a retry: ignored
        {"model": "m", "input_tokens": 1},                                                             # an LLM call
    ]
    st = compare.run_stats(recs)
    assert st == {"evals": 4, "dup_rate": 0.25, "repeat_fail_rate": 0.5}


def test_observe_only_logging_changes_nothing(monkeypatch, tmp_path):
    import asyncio
    monkeypatch.delenv(integrity.FLAG_ENV, raising=False)
    monkeypatch.setenv(integrity.OBSERVE_ENV, "1")
    monkeypatch.setenv("OE_BEDROCK_LEDGER", str(tmp_path / "l.jsonl"))

    async def original(self, code, pid=""):
        return {"combined_score": 0.0, "evaluator_failed": 1.0}

    m = asyncio.run(integrity.wrap(original)(object(), "x = 1", "p1"))
    assert m == {"combined_score": 0.0, "evaluator_failed": 1.0}              # not retried, not raised
    rec = json.loads((tmp_path / "l.jsonl").read_text().splitlines()[0])
    assert rec["class"] == "evaluator_failed" and rec["code_hash"] == integrity.code_hash("x=1")


def test_compare_end_to_end_on_the_standin(tmp_path):
    (tmp_path / "pricing.yaml").write_text("models:\n  oeb-fake: {input: 0.001, output: 0.002}\n")
    (tmp_path / "arms.yaml").write_text(f"""initial: {STANDIN / 'initial_program.py'}
evaluator: {STANDIN / 'evaluator.py'}
config: {STANDIN / 'config.yaml'}
iterations: 20
seeds: [0, 1]
pricing: pricing.yaml
verify_seeds: [0, 1]
arms:
  stock: {{}}
  integrity: {{env: {{OE_BEDROCK_FITNESS_INTEGRITY: "1"}}}}
""")
    r = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "compare", str(tmp_path / "arms.yaml"),
                        "--out", str(tmp_path / "out")], capture_output=True, text=True, env={**os.environ},
                       timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    s = json.loads((tmp_path / "out" / "results.json").read_text())
    assert set(s["arms"]) == {"stock", "integrity"} and 0.95 < s["initial_heldout"] < 1.05
    for a in s["arms"].values():
        assert a["runs"] == 2 and a["calls"][0] == 20 and a["evals"][0] > 0 and a["llm_usd"][0] > 0
        assert a["heldout"][0] is not None and a["dup_rate"][0] is not None
    assert "stock" in r.stdout and "verified" in r.stdout


def test_bestofn_arm_makes_the_same_calls_from_the_initial_program_only(tmp_path):
    (tmp_path / "arms.yaml").write_text(f"""initial: {STANDIN / 'initial_program.py'}
evaluator: {STANDIN / 'evaluator.py'}
config: {STANDIN / 'config.yaml'}
iterations: 12
seeds: [0]
verify_seeds: [0, 1]
report: [true_score, not_returned]
nulls: nulls.json
hit: 1.0
arms:
  evolve: {{}}
  best_of_n: {{kind: bestofn}}
""")
    n = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "nulls", str(STANDIN / "initial_program.py"),
                        str(STANDIN / "evaluator.py"), "--seeds", "0,1", "--out", str(tmp_path / "nulls.json")],
                       capture_output=True, text=True, env={**os.environ}, timeout=300)
    assert n.returncode == 0, n.stderr[-2000:]
    r = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "compare", str(tmp_path / "arms.yaml"),
                        "--out", str(tmp_path / "out")], capture_output=True, text=True, env={**os.environ},
                       timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    s = json.loads((tmp_path / "out" / "results.json").read_text())
    assert all(a["above_null_rate"] is not None and a["above_bar_rate"] == {} for a in s["arms"].values())
    assert "> null" in r.stdout
    assert s["arms"]["best_of_n"]["calls"][0] == s["arms"]["evolve"]["calls"][0] == 12
    assert s["arms"]["best_of_n"]["heldout"][0] is not None
    for a in s["arms"].values():                       # a held-out metric of each winner, per arm
        assert 0.5 < a["report"]["true_score"][0] < 2 and a["report"]["not_returned"] == [None, None]
    header = next(l for l in r.stdout.splitlines() if l.startswith("arm"))
    assert "true_score" in header and "not_returned" not in header
    run = tmp_path / "out" / "best_of_n" / "s0" / "run"
    samples = [json.loads(l) for l in (run / "samples.jsonl").read_text().splitlines()]
    assert sorted(x["i"] for x in samples) == list(range(1, 13))
    assert all(x["model"] == "oeb-fake" for x in samples)            # each sample records its model (#102)
    h = s["arms"]["best_of_n"]["hit_rates"]["oeb-fake"]
    assert h["n"] == 12 and 0 <= h["hits"] <= 12 and h["ci95"][0] <= h["rate"] <= h["ci95"][1]
    assert "hit_rates" not in s["arms"]["evolve"] and "hits >= threshold, oeb-fake" in r.stdout
    progs = [json.loads(f.read_text()) for f in (run / "checkpoints" / "checkpoint_12" / "programs").glob("*.json")]
    root = [p for p in progs if p.get("parent_id") is None]
    assert len(root) == 1 and all(p["parent_id"] == root[0]["id"] for p in progs if p is not root[0])


def test_unknown_arm_kind_is_a_failed_run_not_a_crash(tmp_path):
    spec = {"initial": str(STANDIN / "initial_program.py"), "evaluator": str(STANDIN / "evaluator.py"),
            "config": str(STANDIN / "config.yaml"), "iterations": 1}
    res = compare._one(spec, tmp_path, "x", {"kind": "nope"}, 0, None)
    assert res.error and "nope" in res.error


def test_table_shows_cpu_ratio_by_default_only_when_returned():
    base = {"runs": 1, "best_train": (1.0, 0.0), "heldout": (1.0, 0.0), "verified_rate": 1.0,
            "usd_per_verified": None, "calls": (1, 0.0), "llm_usd": (None, None), "dup_rate": (0.0, 0.0),
            "repeat_fail_rate": (None, None)}
    with_cpu = {"initial_heldout": 1.0, "arms": {"a": {**base, "report": {"cpu_ratio": (1.5, 0.1)}},
                                                  "b": {**base, "report": {"cpu_ratio": (None, None)}}}}
    t = compare.table(with_cpu)
    assert "cpu_ratio" in t.splitlines()[1] and "1.50 ± 0.10" in t
    assert compare.DEFAULT_REPORT == ["cpu_ratio"]
    without = {"initial_heldout": 1.0, "arms": {"a": {**base, "report": {"cpu_ratio": (None, None)}}}}
    assert "cpu_ratio" not in compare.table(without)


def test_without_heldout_the_verified_rate_is_blank_not_zero(tmp_path, monkeypatch):
    def fake_one(spec, root, arm, armspec, seed, ih, matched=None):
        return compare.RunResult(arm, seed, best_train=2.0, calls=5, evals=5)
    monkeypatch.setattr(compare, "_one", fake_one)
    (tmp_path / "arms.yaml").write_text("initial: i.py\nevaluator: e.py\nconfig: c.yaml\niterations: 5\n"
                                        "seeds: [0, 1]\narms:\n  a: {}\n")
    s = compare.run(str(tmp_path / "arms.yaml"), str(tmp_path / "out"))
    assert s["arms"]["a"]["verified_rate"] is None and s["arms"]["a"]["best_train"] == (2.0, 0.0)
    row = compare.table(s).splitlines()[-1]
    assert "0%" not in row


def test_hit_rates_group_by_model_with_wilson_intervals():
    samples = [{"model": "a", "metrics": {"combined_score": v}} for v in (0.0, 60.0, 99.0, 10.0)] + \
              [{"model": "b", "metrics": {"combined_score": 70.0}}, {"error": "no diff"}]
    h = compare.hit_rates(samples, 50.0)
    assert h["a"]["hits"] == 2 and h["a"]["n"] == 4 and h["a"]["rate"] == 0.5
    assert h["b"] == {"n": 1, "hits": 1, "rate": 1.0, "ci95": compare.wilson(1, 1)}
    assert h["unknown"]["n"] == 1 and h["unknown"]["hits"] == 0
    lo, hi = compare.wilson(2, 150)                      # Haiku on L2-50 (#45): 2 of 150
    assert 0.002 < lo < 0.013 < hi < 0.05


def test_budget_bests_credit_each_evaluation_to_the_calls_before_it():
    call = {"model": "m"}
    out = lambda v, c="scored": {"kind": "outcome", "class": c, "attempt": 0, "score": v}  # noqa: E731
    recs = [out(1.0), call, out(1.2), call, out(0.0, "candidate_failed"), call, out(1.5), call, call, out(1.4)]
    assert compare.budget_bests(recs, [0, 1, 2, 3, 5]) == {0: 1.0, 1: 1.2, 2: 1.2, 3: 1.5, 5: 1.5}
    samples = [{"i": 1, "metrics": {"combined_score": 1.1}}, {"i": 3, "metrics": {"combined_score": 2.0}},
               {"i": 2, "error": "no diff"}]
    assert compare.budget_bests([out(1.0)], [1, 2, 3], samples) == {1: 1.1, 2: 1.1, 3: 2.0}


def test_budgets_and_a_dollar_matched_bestofn_arm(tmp_path):
    (tmp_path / "pricing.yaml").write_text("models:\n  oeb-fake: {input: 0.001, output: 0.002}\n")
    (tmp_path / "arms.yaml").write_text(f"""initial: {STANDIN / 'initial_program.py'}
evaluator: {STANDIN / 'evaluator.py'}
config: {STANDIN / 'config.yaml'}
iterations: 10
seeds: [0]
pricing: pricing.yaml
budgets: [2, 5, 10]
hit: 1.0
arms:
  evolve: {{}}
  bon_usd: {{kind: bestofn, match: {{arm: evolve, by: usd}}}}
""")
    r = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "compare", str(tmp_path / "arms.yaml"),
                        "--out", str(tmp_path / "out")], capture_output=True, text=True, env={**os.environ},
                       timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    s = json.loads((tmp_path / "out" / "results.json").read_text())
    ev, bon = s["arms"]["evolve"], s["arms"]["bon_usd"]
    b = [ev["budgets"][k]["best"][0] for k in ("2", "5", "10")]
    assert b == sorted(b) and b[-1] == pytest.approx(ev["best_train"][0])        # prefixes rise to the final best
    assert ev["budgets"]["10"]["found"]["runs"] == 1
    target = next(x for x in s["runs"] if x["arm"] == "bon_usd")["extra"]["matched_usd_target"]
    assert target == pytest.approx(ev["llm_usd"][0])
    assert bon["llm_usd"][0] >= target * 0.999                                   # spent at least evolution's $
    assert "at 10 calls: best" in r.stdout


def test_an_external_no_llm_arm_sits_in_the_same_table(tmp_path):
    space = STANDIN / "space.py"
    (tmp_path / "arms.yaml").write_text(f"""initial: {STANDIN / 'initial_program.py'}
evaluator: {STANDIN / 'evaluator.py'}
config: {STANDIN / 'config.yaml'}
iterations: 24
seeds: [0, 1]
budgets: [8, 24]
arms:
  evolve: {{}}
  tuner: {{kind: external, command: [oe-bedrock, tune, "{{initial}}", "{{evaluator}}", --space, "{space}",
                                     --budget, "{{iterations}}", --seed, "{{seed}}", --output, "{{out}}"]}}
""")
    r = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "compare", str(tmp_path / "arms.yaml"),
                        "--out", str(tmp_path / "out")], capture_output=True, text=True, env={**os.environ},
                       timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    s = json.loads((tmp_path / "out" / "results.json").read_text())
    t = s["arms"]["tuner"]
    assert t["runs"] == 2 and t["calls"][0] == 0 and t["evals"][0] == 24          # no LLM; 24 distinct evaluations
    assert t["best_train"][0] > 1.5                                               # near the 1.821 optimum in 24 of 72
    assert t["budgets"]["8"]["best"][0] <= t["budgets"]["24"]["best"][0]
    info = json.loads((tmp_path / "out" / "tuner" / "s0" / "run" / "best" / "best_program_info.json").read_text())
    assert set(info["config"]) == {"block", "unroll", "fuse_bias"} and "tuner" in r.stdout


def test_a_run_whose_calls_or_evaluations_failed_is_invalid(tmp_path):
    run = tmp_path / "s0"
    (run / "run" / "logs").mkdir(parents=True)
    assert compare.run_validity(run, 50) is None
    (run / "run" / "logs" / "x.log").write_text("Iteration 1 error: LLM generation failed: Could not connect\n" * 6)
    assert "6 of 50 LLM calls failed" in compare.run_validity(run, 50)
    (run / "run" / "logs" / "x.log").write_text("")
    (run / "run" / "samples.jsonl").write_text("\n".join(json.dumps(
        {"i": i, **({"error": "EvaluationSkipped: evaluator failed on all 3 attempts"} if i < 44 else {"metrics": {}})})
        for i in range(50)))
    assert "44 of 50 evaluations skipped" in compare.run_validity(run, 50)
