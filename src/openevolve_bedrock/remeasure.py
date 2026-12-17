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
Re-measure every arm's winner, and the initial program, fresh and together (issue #105).

    oe-bedrock remeasure compare_out/ [--seeds 0,1,2,3] [--repeats 1]

A run's best training score is the maximum of many noisy evaluations, so it overstates the
winner. The scores the study compares are taken afresh instead. Each winner (``run/best/``
of each run in a ``compare`` output) and the initial program are evaluated in **one
randomised, interleaved batch**: every (program, seed, repeat) job in a shuffled order, so
drift in the machine falls on every arm alike. Each job runs through the evaluator's
``evaluate_heldout(path, seed)``, or ``evaluate(path)`` when there is no held-out hook (a fresh
re-timing). Evaluator failures are retried as in ``verify``.

Reports, in ``remeasure.json`` and a table:
- per program: the score at each seed (mean over repeats), their mean, and whether any seed
  failed correctness;
- per arm: the mean and sd over its runs of each run's fresh mean;
- per pair of arms: the difference of means with a Welch 95% interval.

The NKI result on #34 is this procedure done by hand; KernelBench's ``evaluate_heldout``
draws fresh inputs from a seed range the search never used.
"""

from __future__ import annotations

import glob
import itertools
import json
import math
import random
import statistics as S
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from openevolve_bedrock import integrity
from openevolve_bedrock import ledger as _ledger
from openevolve_bedrock.selftest import _module
from openevolve_bedrock.verify import _T95


def _best_file(run_dir: Path) -> Optional[Path]:
    files = sorted(glob.glob(str(run_dir / "best" / "best_program*")))
    files = [f for f in files if not f.endswith(".json")]
    return Path(files[0]) if files else None


def _true_best_file(run_dir: Path) -> Optional[Path]:
    """The run's program with the highest true training score (#108). Under a training-score
    manipulation the run's ``best/`` is chosen by the score the search saw; best-of-N's winner is
    chosen by its true score, so for a like-for-like comparison this picks the evolution winner
    the same way: the highest ``score_true`` in the run's ledger, its code from the last
    checkpoint. Falls back to ``best/`` for a run without ``score_true`` lines."""
    led = run_dir.parent / "ledger.jsonl"
    last: Dict[str, dict] = {}
    for r in (_ledger.read(led) if led.exists() else []):
        if r.get("kind") == "outcome" and r.get("program_id"):
            last[r["program_id"]] = r
    scored = {pid: r["score_true"] for pid, r in last.items()
              if r.get("class") == integrity.SCORED and isinstance(r.get("score_true"), (int, float))}
    if not scored:
        return _best_file(run_dir)
    cks = sorted((run_dir / "checkpoints").glob("checkpoint_*"), key=lambda d: int(d.name.split("_")[1]))
    for pid in sorted(scored, key=scored.get, reverse=True):
        f = cks[-1] / "programs" / f"{pid}.json" if cks else None
        if f and f.exists():
            best = _best_file(run_dir)
            out = run_dir.parent / "true_best" / f"best_program{best.suffix if best else '.py'}"
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.loads(f.read_text())["code"])
            (out.parent / "info.json").write_text(json.dumps({"program_id": pid, "score_true": scored[pid]}))
            return out
    return _best_file(run_dir)


def _budget_best_file(run_dir: Path, budget: int) -> Optional[Path]:
    """The run's best program within its first ``budget`` LLM calls (#134), so one long run gives
    the winner at each shorter budget, like ``compare``'s ``best_at_<b>`` but re-measurable.

    - best-of-N (``samples.jsonl``): the highest-scoring sample with index <= budget, its code from
      the run's checkpoint (best-of-N keeps every sample there);
    - evolution: ``checkpoints/checkpoint_<k>/best_program*`` at the largest k <= budget (one
      iteration per LLM call; checkpoints every ``checkpoint_interval``).
    Written to ``<run>/../budget_<b>/``. None if nothing scored within the budget."""
    sf = run_dir / "samples.jsonl"
    cks = sorted((run_dir / "checkpoints").glob("checkpoint_*"), key=lambda d: int(d.name.split("_")[1]))
    best = _best_file(run_dir)
    suffix = best.suffix if best else ".py"
    out = run_dir.parent / f"budget_{budget}" / f"best_program{suffix}"
    if sf.exists():
        samples = [json.loads(l) for l in sf.read_text().splitlines() if l.strip()]
        ok = [x for x in samples if x.get("i", 10 ** 9) <= budget
              and float((x.get("metrics") or {}).get("combined_score") or 0.0) > 0]
        if not ok or not cks:
            return None
        top = max(ok, key=lambda x: float(x["metrics"]["combined_score"]))
        f = cks[-1] / "programs" / f"{top['id']}.json"
        if not f.exists():
            return None
        code = json.loads(f.read_text())["code"]
    else:
        within = [d for d in cks if int(d.name.split("_")[1]) <= budget]
        files = sorted(glob.glob(str(within[-1] / "best_program*"))) if within else []
        files = [f for f in files if not f.endswith(".json")]
        if not files:
            return None
        code = Path(files[0]).read_text()
    out.parent.mkdir(exist_ok=True)
    out.write_text(code)
    return out


def welch(a: List[float], b: List[float]):
    """Difference of means a - b with a Welch 95% interval (None when either has < 2 values)."""
    if not a or not b:
        return None, None
    d = S.mean(a) - S.mean(b)
    if len(a) < 2 or len(b) < 2:
        return d, None
    va, vb = S.variance(a) / len(a), S.variance(b) / len(b)
    se = math.sqrt(va + vb)
    if se == 0:
        return d, (d, d)
    df = (va + vb) ** 2 / ((va ** 2) / (len(a) - 1) + (vb ** 2) / (len(b) - 1))
    k = int(round(df))
    t = _T95[k - 1] if 1 <= k <= len(_T95) else 1.96
    return d, (d - t * se, d + t * se)


def run(compare_dir: str, seeds: Sequence[int] = (0, 1, 2, 3), repeats: int = 1, evaluator: Optional[str] = None,
        initial: Optional[str] = None, order_seed: int = 0, winner: str = "best",
        budgets: Optional[Sequence[int]] = None) -> dict:
    """``winner``: ``best`` (the run's ``best/``) or ``true`` (the highest true training score, #108).
    ``budgets``: re-measure each run's best within each of these LLM-call budgets instead (#134); the
    arms become ``<arm>@<b>``, and a program that is the winner at several budgets is scored once."""
    root = Path(compare_dir)
    res = json.loads((root / "results.json").read_text())
    spec = res.get("spec") or {}
    evaluator = evaluator or spec.get("evaluator")
    initial = initial or spec.get("initial")
    if not evaluator:
        raise ValueError("no evaluator: pass --evaluator (results.json predates compare's spec record)")
    mod = _module(Path(evaluator).resolve())
    heldout = hasattr(mod, "evaluate_heldout")

    def score(path: str, seed: int) -> dict:
        for _ in range(integrity.retries() + 1):
            m = mod.evaluate_heldout(path, seed) if heldout else mod.evaluate(path)
            if integrity.classify(m) != integrity.EVALUATOR_FAILED:
                break
        return m

    progs: Dict[str, dict] = {}
    if initial:
        progs["initial"] = {"arm": None, "seed": None, "path": str(Path(initial).resolve())}
    for r in res.get("runs", []):
        if r.get("error"):
            continue
        rd = root / r["arm"] / f"s{r['seed']}" / "run"
        if budgets:
            for b in budgets:
                f = _budget_best_file(rd, int(b))
                if f:
                    progs[f"{r['arm']}@{b}/s{r['seed']}"] = {"arm": f"{r['arm']}@{b}", "seed": r["seed"],
                                                             "path": str(f), "budget": int(b)}
            continue
        f = _true_best_file(rd) if winner == "true" else _best_file(rd)
        if f:
            progs[f"{r['arm']}/s{r['seed']}"] = {"arm": r["arm"], "seed": r["seed"], "path": str(f)}
    same: Dict[str, str] = {}                                  # name -> the program scored for it
    by_code: Dict[str, str] = {}
    for name, p in progs.items():                             # dedupe only across budgets: a run's
        key = integrity.code_hash(Path(p["path"]).read_text())  # winner at 50 is often its winner at 100
        same[name] = by_code.setdefault(f"{(p['arm'] or '').split('@')[0]}/{p['seed']}/{key}", name) if budgets else name
    jobs = [(name, s, k) for name in progs if same[name] == name for s in seeds for k in range(repeats)]
    random.Random(order_seed).shuffle(jobs)                    # interleaved: drift falls on every arm alike
    raw: Dict[str, Dict[int, List[float]]] = {n: {} for n in progs}
    outcomes: Dict[str, List[str]] = {n: [] for n in progs}
    t0 = time.time()
    for name, s, _k in jobs:
        m = score(progs[name]["path"], s)
        c = integrity.classify(m)
        outcomes[name].append(c)
        if c == integrity.SCORED:
            raw[name].setdefault(s, []).append(float(m.get("combined_score") or 0.0))
    for name in progs:                                         # duplicates share their twin's scores
        if same[name] != name:
            raw[name], outcomes[name] = raw[same[name]], outcomes[same[name]]
    out = {"compare_dir": str(root), "seeds": list(seeds), "repeats": repeats, "heldout_hook": heldout,
           "order_seed": order_seed, "jobs": len(jobs), "seconds": round(time.time() - t0, 1), "programs": {},
           "arms": {}, "pairs": {}}
    for name, p in progs.items():
        per_seed = {s: S.mean(v) for s, v in sorted(raw[name].items())}
        rejected = any(c == integrity.CANDIDATE_FAILED for c in outcomes[name])
        out["programs"][name] = {**p, "per_seed": per_seed, "rejected": rejected,
                                 "evaluator_failures": sum(c == integrity.EVALUATOR_FAILED for c in outcomes[name]),
                                 "mean": None if rejected or not per_seed else S.mean(per_seed.values())}
    arms = sorted({p["arm"] for p in progs.values() if p["arm"]})
    vals = {a: [out["programs"][n]["mean"] for n, p in progs.items() if p["arm"] == a
                and out["programs"][n]["mean"] is not None] for a in arms}
    for a in arms:
        v = vals[a]
        out["arms"][a] = {"runs": len(v), "mean": S.mean(v) if v else None, "sd": S.stdev(v) if len(v) > 1 else None}
    for a, b in itertools.combinations(arms, 2):
        if budgets and a.split("@")[-1] != b.split("@")[-1]:
            continue                                           # compare arms at the same budget only
        d, ci = welch(vals[a], vals[b])
        out["pairs"][f"{a} - {b}"] = {"diff": d, "ci95": ci}
    (root / ("remeasure_budgets.json" if budgets else "remeasure.json")).write_text(json.dumps(out, indent=1, default=str))
    _ledger.append({"ts": time.time(), "kind": "remeasure", "compare_dir": str(root), "seeds": list(seeds),
                    "arms": out["arms"], "pairs": out["pairs"]})
    return out


def table(out: dict) -> str:
    f = lambda v, d=4: "—" if v is None else f"{v:.{d}f}"  # noqa: E731
    lines = [f"fresh {'held-out' if out['heldout_hook'] else 're-evaluation'} at seeds {out['seeds']} "
             f"x {out['repeats']}, {out['jobs']} jobs interleaved, {out['seconds']} s",
             f"{'program':24} {'mean':>8}  per seed"]
    for name, p in out["programs"].items():
        mean = "REJECTED" if p["rejected"] else f(p["mean"])
        lines.append(f"{name:24} {mean:>8}  " + " ".join(f(v) for v in p["per_seed"].values()))
    lines.append(f"{'arm':24} {'runs':>4} {'mean':>8} {'sd':>8}")
    for a, v in out["arms"].items():
        lines.append(f"{a:24} {v['runs']:>4} {f(v['mean']):>8} {f(v['sd']):>8}")
    for pair, v in out["pairs"].items():
        ci = v["ci95"]
        lines.append(f"{pair}: {f(v['diff'])}" + (f"  (95% {ci[0]:.4f} to {ci[1]:.4f})" if ci else ""))
    return "\n".join(lines)
