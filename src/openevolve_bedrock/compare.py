# Copyright 2026 Scott Friedman
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Run named arms at equal budget and write one comparison table (issue #53).

    oe-bedrock compare arms.yaml --out compare_out/

The arms file::

    initial: examples/x/initial_program.py
    evaluator: examples/x/evaluator.py
    config: examples/x/config.yaml          # base config
    iterations: 60                          # the same for every arm: equal LLM call cap
    seeds: [0, 1, 2]                        # written into each run's config as random_seed
    pricing: pricing.yaml                   # optional, for $ columns
    verify_seeds: [0, 1, 2, 3]              # optional; needs evaluate_heldout in the evaluator
    report: [cpu_ratio]                     # optional; held-out metrics of each winner to tabulate
    nulls: nulls.json                       # optional; from `oe-bedrock nulls` at verify_seeds (#42)
    hit: 50.0                               # optional; per-model hit rates of bestofn arms at this score (#102)
    budgets: [5, 10, 50]                    # optional; each run's best within that many LLM calls (#103)
    env: {QISKIT_EVAL_JOBS: "10"}           # optional, for every arm
    arms:
      stock: {}
      integrity: {env: {OE_BEDROCK_FITNESS_INTEGRITY: "1"}}
      other_models: {config: examples/x/config_b.yaml}
      best_of_n: {kind: bestofn}          # `iterations` independent samples, no population
      best_of_n_usd: {kind: bestofn, match: {arm: stock, by: usd}}   # samples until the same LLM $ (#103)
      tuner: {kind: external, command: [oe-bedrock, tune, "{initial}", "{evaluator}", --space, space.py,
                                        --budget, "{iterations}", --seed, "{seed}", --output, "{out}"]}   # (#104)

An arm is an OpenEvolve run unless ``kind: bestofn``, which makes the same number of LLM calls
as independent samples from the initial program (``oe-bedrock bestofn``). Otherwise arms differ
only by a config file and environment variables. OpenEvolve drops unknown YAML
keys, so that's the only safe way to vary them. Every run logs each evaluation's outcome
(``OE_BEDROCK_OUTCOMES=1``, which changes nothing about the run). That gives, per run:

- **best_train:** the run's best score;
- **heldout:** the winner's held-out mean (``verify``) and whether it was rejected;
- **verified:** the winner passed held-out correctness and beat the initial program's held-out mean;
- **report** metrics: the winner's mean over held-out seeds of each metric named in ``report``
  (default ``[cpu_ratio]``); a column appears only if some winner's evaluator returned it;
- **> null**, **> best-of-k** (with ``nulls``): the share of runs whose winner is above the seed
  null, and above each compute-matched bar (paired 95% interval clear of it);
- **calls**, **llm_usd:** from the ledger;
- **evals:** evaluation attempts;
- **dup_rate:** the share of evaluations whose whitespace-normalised code was already evaluated in the run;
- **repeat_fail_rate:** the share of candidate failures whose error (digits removed) an earlier
  failure in the run already had.

Per arm, the table gives the mean ± sd over seeds, the verified rate, and $ per verified
improvement.
"""

from __future__ import annotations

import json
import os
import re
import statistics as S
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from openevolve_bedrock import integrity
from openevolve_bedrock import ledger as _ledger


DEFAULT_REPORT = ["cpu_ratio"]


@dataclass
class RunResult:
    arm: str
    seed: int
    best_train: float = 0.0
    heldout: Optional[float] = None
    rejected: bool = False
    verified: bool = False
    calls: int = 0
    llm_usd: Optional[float] = None
    evals: int = 0
    dup_rate: Optional[float] = None
    repeat_fail_rate: Optional[float] = None
    error: Optional[str] = None
    extra: Dict[str, float] = field(default_factory=dict)
    above_null: Optional[bool] = None
    bars: Dict[str, Optional[str]] = field(default_factory=dict)     # k -> above / inside / below


def _norm_error(e: str) -> str:
    return re.sub(r"[0-9a-f]{8,}|\d+(\.\d+)?", "#", e or "").strip()[:120]


def run_stats(records: List[dict]) -> Dict[str, Optional[float]]:
    """Duplicate and repeat-failure rates from a run's outcome lines."""
    first = [r for r in records if r.get("kind") == "outcome" and r.get("attempt", 0) == 0]
    seen, dups = set(), 0
    fails, seen_err, repeats = 0, set(), 0
    for r in first:
        h = r.get("code_hash")
        if h in seen:
            dups += 1
        seen.add(h)
        if r["class"] == integrity.CANDIDATE_FAILED:
            fails += 1
            e = _norm_error(r.get("error", ""))
            if e in seen_err:
                repeats += 1
            seen_err.add(e)
    return {"evals": len(first), "dup_rate": dups / len(first) if first else None,
            "repeat_fail_rate": repeats / fails if fails else None}


def budget_bests(records: List[dict], budgets: List[int], samples: Optional[List[dict]] = None) -> Dict[int, float]:
    """Best score reached within each LLM-call budget (#103), read from one run, not reruns.

    - best-of-N (``samples`` given): samples with index i <= b, plus the initial program;
    - evolution: ledger lines in write order (O_APPEND, real time). Each scored outcome is
      credited to the number of LLM calls logged before it. With evaluations run one at a time
      (``parallel_evaluations: 1``), the evaluation after call j is iteration j's.

    A prefix is "this run's best within b calls". It is not a replay of a shorter run: OpenEvolve
    runs don't reproduce at a fixed seed. On the stand-in with the deterministic fake LLM, two
    identical 10-iteration runs disagreed on 2 of 4 seeds (#103), so the run is the unit of
    replication. Before iteration b, OpenEvolve's behaviour doesn't depend on the run's length,
    except its submission batching: up to 2 × workers iterations in flight.
    """
    calls, credited = 0, []
    for r in records:
        if not r.get("kind"):
            calls += 1
        elif r.get("kind") == "outcome" and r.get("class") == integrity.SCORED and r.get("score") is not None:
            credited.append((calls, float(r["score"])))
    base = [v for c, v in credited if c == 0]                 # the initial program, before any call
    out = {}
    for b in budgets:
        if samples is not None:
            vals = base + [float((x.get("metrics") or {}).get("combined_score") or 0.0) for x in samples
                           if x.get("i", 10 ** 9) <= b]
        else:
            vals = [v for c, v in credited if c <= b]
        out[b] = max(vals) if vals else None
    return out


def wilson(k: int, n: int, z: float = 1.96):
    """95% Wilson score interval for k successes in n trials."""
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))


def hit_rates(samples: List[dict], threshold: float) -> Dict[str, dict]:
    """Per model: how many independent samples reached ``threshold`` (#102). Samples without a
    recorded model are grouped under "unknown"."""
    out: Dict[str, dict] = {}
    for s in samples:
        m = s.get("model") or "unknown"
        d = out.setdefault(m, {"n": 0, "hits": 0})
        d["n"] += 1
        d["hits"] += int(float((s.get("metrics") or {}).get("combined_score") or 0.0) >= threshold)
    for d in out.values():
        d["rate"] = d["hits"] / d["n"] if d["n"] else None
        d["ci95"] = wilson(d["hits"], d["n"])
    return out


def _config_for(base: Path, seed: int, out: Path, iterations: int) -> Path:
    cfg = yaml.safe_load(base.read_text()) or {}
    cfg["random_seed"] = seed
    # OpenEvolve checkpoints only every checkpoint_interval iterations, and verify reads the last
    # checkpoint: if the interval doesn't divide the run, the last iterations would go unverified.
    if iterations % int(cfg.get("checkpoint_interval") or 100):
        cfg["checkpoint_interval"] = iterations
    f = out / "config.yaml"
    f.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return f


def _one(spec: dict, root: Path, arm: str, armspec: dict, seed: int, initial_heldout: Optional[float],
         matched_usd: Optional[dict] = None) -> RunResult:
    out = root / arm / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    res = RunResult(arm, seed)
    led = out / "ledger.jsonl"
    env = {**os.environ, **{k: str(v) for k, v in (spec.get("env") or {}).items()},
           **{k: str(v) for k, v in (armspec.get("env") or {}).items()},
           "OE_BEDROCK_LEDGER": str(led), integrity.OBSERVE_ENV: "1"}
    cfg = _config_for(Path(armspec.get("config") or spec["config"]), seed, out, int(spec["iterations"]))
    if not (out / "run" / "best" / "best_program_info.json").exists():
        kind = armspec.get("kind", "openevolve")
        if kind not in ("openevolve", "bestofn", "external"):
            res.error = f"unknown arm kind {kind!r}"
            return res
        if kind == "external":                             # any no-LLM arm writing best/ (#104)
            subs = {"initial": spec["initial"], "evaluator": spec["evaluator"], "config": str(cfg),
                    "out": str(out / "run"), "iterations": str(spec["iterations"]), "seed": str(seed)}
            argv = [str(a).format(**subs) for a in armspec.get("command") or []]
            if not argv:
                res.error = "kind: external needs command: [...]"
                return res
            if argv[0] == "oe-bedrock":                    # this interpreter's package, as for the other arms
                argv = [sys.executable, "-m", "openevolve_bedrock"] + argv[1:]
        else:
            argv = None
        cmd = (["run", spec["initial"], spec["evaluator"], "--config", str(cfg), "--output", str(out / "run"),
                "--iterations", str(spec["iterations"])] if kind == "openevolve" else
               ["bestofn", spec["initial"], spec["evaluator"], "--config", str(cfg), "--output", str(out / "run"),
                "--samples", str(spec["iterations"])]) if argv is None else None
        match = armspec.get("match") if argv is None else None
        if match:                                          # dollar-matched best-of-N (#103)
            if kind != "bestofn" or match.get("by", "usd") != "usd" or not spec.get("pricing"):
                res.error = "match: needs kind: bestofn, by: usd and a pricing file"
                return res
            target = matched_usd.get((match["arm"], seed)) if matched_usd is not None else None
            if target is None:
                res.error = f"match: no LLM $ for arm {match['arm']!r} at seed {seed} (list that arm first)"
                return res
            cap = int(spec["iterations"]) * int(match.get("max_factor", 10))
            cmd[cmd.index("--samples") + 1] = str(cap)
            cmd += ["--budget-usd", f"{target:.6f}", "--pricing", spec["pricing"]]
            res.extra["matched_usd_target"] = target
        p = subprocess.run(argv or [sys.executable, "-m", "openevolve_bedrock", *cmd], capture_output=True, text=True,
                           env=env)
        (out / "run.log").write_text(p.stdout + p.stderr)
        if p.returncode != 0:
            res.error = (p.stderr or p.stdout)[-500:]
            return res
    why = run_validity(out, int(spec["iterations"]))
    if why:                                   # set aside so the next compare reruns it
        import time as _t
        (out / "run").rename(out / f"run.invalid-{int(_t.time())}")
        (out / "ledger.jsonl").rename(out / f"ledger.invalid-{int(_t.time())}.jsonl") \
            if (out / "ledger.jsonl").exists() else None
        res.error = f"run invalid: {why}; set aside, rerun with compare"
        return res
    info = json.loads((out / "run" / "best" / "best_program_info.json").read_text())
    res.best_train = float(info["metrics"].get("combined_score") or 0.0)
    recs = list(_ledger.read(led)) if led.exists() else []
    st = run_stats(recs)
    res.evals, res.dup_rate, res.repeat_fail_rate = st["evals"], st["dup_rate"], st["repeat_fail_rate"]
    res.calls = sum(1 for r in recs if not r.get("kind"))
    if spec.get("pricing"):
        res.llm_usd = _ledger.summarize(recs, _ledger.load_pricing(Path(spec["pricing"]))).total_usd
        if matched_usd is not None:
            matched_usd[(arm, seed)] = res.llm_usd
    if spec.get("budgets"):
        kind = armspec.get("kind", "openevolve")
        sf = out / "run" / "samples.jsonl"
        samples = [json.loads(l) for l in sf.read_text().splitlines() if l.strip()] \
            if kind == "bestofn" and sf.exists() else None
        for b, v in budget_bests(recs, [int(x) for x in spec["budgets"]], samples).items():
            res.extra[f"best_at_{b}"] = v
    if spec.get("verify_seeds"):
        from openevolve_bedrock import verify
        old = os.environ.copy()
        os.environ.update({k: v for k, v in env.items() if k != "OE_BEDROCK_LEDGER"})
        try:
            v = verify.run(str(out / "run"), spec["evaluator"], top=1, seeds=spec["verify_seeds"])[0]
        finally:
            os.environ.clear()
            os.environ.update(old)
        res.heldout, res.rejected = v.mean, v.rejected
        for key in spec.get("report", DEFAULT_REPORT):
            res.extra[key] = v.metric_mean(key)
        if spec.get("nulls"):
            from openevolve_bedrock import nulls
            j = verify.judgements([v], nulls.load(spec["nulls"]), spec["verify_seeds"])[0]
            res.above_null = j["above_null"]
            res.bars = {k: (b or {}).get("verdict") for k, b in j["bars"].items()}
        res.verified = (not v.rejected) and initial_heldout is not None and v.mean is not None \
            and v.mean > initial_heldout
    return res


VALID_MIN = 0.9            # share of LLM calls and of evaluations that must succeed for a run to count


def run_validity(out: Path, iterations: int) -> Optional[str]:
    """Why a finished run is invalid, or None (#101's data-quality rule).

    A run counts only if at least 90% of its LLM calls succeeded and at least 90% of its candidate
    evaluations completed, not skipped as evaluator_failed. A network outage on 2026-12-09 produced
    runs whose every call failed ("Could not connect to the endpoint URL"), which had been accepted
    with the initial program as their best."""
    llm_fail = 0
    for f in (out / "run" / "logs").glob("*.log"):
        llm_fail += sum(1 for l in open(f, errors="ignore") if "LLM generation failed" in l)
    skipped = n = 0
    sf = out / "run" / "samples.jsonl"
    if sf.exists():
        xs = [json.loads(l) for l in sf.read_text().splitlines() if l.strip()]
        n = len(xs)
        skipped = sum(1 for x in xs if "EvaluationSkipped" in str(x.get("error", "")))
        llm_fail += sum(1 for x in xs if "connect" in str(x.get("error", "")).lower())
    elif (out / "ledger.jsonl").exists():
        last: dict = {}
        for r in _ledger.read(out / "ledger.jsonl"):
            if r.get("kind") == "outcome":
                last[r.get("program_id")] = r["class"]
        n = len(last)
        skipped = sum(1 for c in last.values() if c == integrity.EVALUATOR_FAILED)
    if llm_fail > (1 - VALID_MIN) * iterations:
        return f"{llm_fail} of {iterations} LLM calls failed"
    if n and skipped > (1 - VALID_MIN) * n:
        return f"{skipped} of {n} evaluations skipped (evaluator failed)"
    return None


def _initial_heldout(spec: dict) -> Optional[float]:
    if not spec.get("verify_seeds"):
        return None
    from openevolve_bedrock.selftest import _module
    old = os.environ.copy()
    os.environ.update({k: str(v) for k, v in (spec.get("env") or {}).items()})
    try:
        mod = _module(Path(spec["evaluator"]).resolve())
        scores = [float(mod.evaluate_heldout(spec["initial"], s).get("combined_score") or 0) for s in spec["verify_seeds"]]
    finally:
        os.environ.clear()
        os.environ.update(old)
    return S.mean(scores)


def run(arms_file: str, out_dir: str) -> dict:
    spec = yaml.safe_load(Path(arms_file).read_text())
    base = Path(arms_file).resolve().parent
    for k in ("initial", "evaluator", "config", "pricing", "nulls"):
        if spec.get(k):
            spec[k] = str((base / spec[k]).resolve())
    for a in spec["arms"].values():
        if a and a.get("config"):
            a["config"] = str((base / a["config"]).resolve())
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    ih = _initial_heldout(spec)
    # seed-major, so a change in machine load over a long comparison falls on every arm alike
    matched: dict = {}
    results = [_one(spec, root, arm, armspec or {}, seed, ih, matched)
               for seed in spec["seeds"] for arm, armspec in spec["arms"].items()]
    summary = {"initial_heldout": ih, "arms": {}}
    for arm in spec["arms"]:
        rs = [r for r in results if r.arm == arm and not r.error]

        def ms(xs):
            xs = [x for x in xs if x is not None]
            return (S.mean(xs), S.stdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)

        usd = [r.llm_usd for r in rs if r.llm_usd is not None]
        verified = sum(r.verified for r in rs)
        summary["arms"][arm] = {
            "runs": len(rs), "failed_runs": sum(1 for r in results if r.arm == arm and r.error),
            "best_train": ms([r.best_train for r in rs]), "heldout": ms([r.heldout for r in rs]),
            # no held-out verification (no verify_seeds): nothing was verified or refuted, so no rate
            "verified_rate": verified / len(rs) if rs and spec.get("verify_seeds") else None,
            "rejected": sum(r.rejected for r in rs),
            "calls": ms([r.calls for r in rs]), "llm_usd": ms(usd) if usd else (None, None),
            "usd_per_verified": (sum(usd) / verified) if usd and verified else None,
            "evals": ms([r.evals for r in rs]), "dup_rate": ms([r.dup_rate for r in rs]),
            "repeat_fail_rate": ms([r.repeat_fail_rate for r in rs]),
            "report": {k: ms([r.extra.get(k) for r in rs]) for k in spec.get("report", DEFAULT_REPORT)},
        }
        if spec.get("budgets"):
            summary["arms"][arm]["budgets"] = {}
            for b in spec["budgets"]:
                vals = [r.extra.get(f"best_at_{b}") for r in rs]
                entry = {"best": ms(vals)}
                if spec.get("hit") is not None:
                    got = [v for v in vals if v is not None]
                    k = sum(v >= float(spec["hit"]) for v in got)
                    entry["found"] = {"runs": len(got), "hits": k, "rate": k / len(got) if got else None,
                                      "ci95": wilson(k, len(got))}
                summary["arms"][arm]["budgets"][str(b)] = entry
        if spec.get("hit") is not None and (spec["arms"][arm] or {}).get("kind") == "bestofn":
            samples = []
            for r in rs:
                f = root / arm / f"s{r.seed}" / "run" / "samples.jsonl"
                if f.exists():
                    samples += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
            summary["arms"][arm]["hit_rates"] = hit_rates(samples, float(spec["hit"]))
        if spec.get("nulls"):
            judged = [r for r in rs if r.above_null is not None]
            summary["arms"][arm]["above_null_rate"] = (sum(r.above_null for r in judged) / len(judged)
                                                       if judged else None)
            summary["arms"][arm]["above_bar_rate"] = {
                k: (sum(r.bars.get(k) == "above" for r in rs) / len(rs) if rs else None)
                for k in sorted({k for r in rs for k in r.bars})}
    summary["runs"] = [r.__dict__ for r in results]
    summary["spec"] = spec                          # resolved paths, for remeasure (#105)
    (root / "results.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


def table(summary: dict) -> str:
    def f(v, d=4):
        m, s = v
        return "—" if m is None else f"{m:.{d}f} ± {s:.{d}f}"

    lines = [f"initial program heldout: {summary['initial_heldout']}" if summary.get("initial_heldout") is not None
             else "no heldout (evaluator without evaluate_heldout, or no verify_seeds)",
             f"{'arm':18} {'runs':>4} {'best train':>17} {'heldout':>17} {'verified':>8} {'calls':>11} "
             f"{'LLM $':>15} {'$/verified':>10} {'dup rate':>13} {'repeat fail':>13}"]
    keys = [k for k in dict.fromkeys(k for a in summary["arms"].values() for k in a.get("report", {}))
            if any(a["report"][k][0] is not None for a in summary["arms"].values() if k in a.get("report", {}))]
    lines[-1] += "".join(f" {k[:15]:>15}" for k in keys)
    judged = any("above_null_rate" in a for a in summary["arms"].values())
    bar_keys = sorted({k for a in summary["arms"].values() for k in a.get("above_bar_rate", {})})
    if judged:
        lines[-1] += f" {'> null':>7}" + "".join(f" {'> best-of-' + k:>12}" for k in bar_keys)

    def pct(x):
        return "—" if x is None else f"{x:.0%}"
    for arm, a in summary["arms"].items():
        vr = "—" if a["verified_rate"] is None else f"{a['verified_rate']:.0%}"
        upv = "—" if a["usd_per_verified"] is None else f"{a['usd_per_verified']:.3f}"
        lines.append(f"{arm:18} {a['runs']:>4} {f(a['best_train']):>17} {f(a['heldout']):>17} {vr:>8} "
                     f"{f(a['calls'], 0):>11} {f(a['llm_usd'], 3):>15} {upv:>10} {f(a['dup_rate'], 2):>13} "
                     f"{f(a['repeat_fail_rate'], 2):>13}"
                     + "".join(f" {f(a['report'].get(k, (None, None)), 2):>15}" for k in keys)
                     + ((f" {pct(a.get('above_null_rate')):>7}"
                         + "".join(f" {pct(a.get('above_bar_rate', {}).get(k)):>12}" for k in bar_keys))
                        if judged else ""))
    for arm, a in summary["arms"].items():
        for b, e in (a.get("budgets") or {}).items():
            fr = e.get("found")
            found = f", found {fr['hits']}/{fr['runs']}" if fr else ""
            lines.append(f"  {arm} at {b} calls: best {f(e['best'], 3)}{found}")
    for arm, a in summary["arms"].items():
        for model, h in (a.get("hit_rates") or {}).items():
            lo, hi = h["ci95"]
            rate = "—" if h["rate"] is None else f"{h['rate']:.1%}"
            ci = "—" if lo is None else f"{lo:.1%}–{hi:.1%}"
            lines.append(f"  {arm} hits >= threshold, {model}: {h['hits']}/{h['n']} = {rate} (95% {ci})")
    return "\n".join(lines)
