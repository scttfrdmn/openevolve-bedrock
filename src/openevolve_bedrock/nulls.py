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
The two measurements that set the bar for any held-out claim (issue #42).

    oe-bedrock nulls initial_program.py evaluator.py --seeds 0,1,2,3 --out nulls.json
    oe-bedrock verify run_dir --evaluator evaluator.py --nulls nulls.json

1. **Seed null.** ``--replicates`` programs that make no real change to the initial program,
   each scored at the held-out seeds. The spread of their means, and the initial program's own
   mean, is the noise floor: a candidate's held-out mean is **above the null** only if it beats
   all of them at the same seeds. The evaluator may define the replicates::

       def evaluate_null(program_path: str, seed: int, replicate: int) -> dict

   (Qiskit: the initial program with its transpiler seed shifted). Without the hook, replicate
   ``r`` is ``evaluate_heldout(initial, seed + 1000 * (r + 1))``, which only means something for
   an evaluator whose noise comes from its seed. If that fails, the null is reported missing.

2. **Compute-matched bar.** Best-of-k of the initial program at k times its cost, from the hook::

       def evaluate_bar(program_path: str, seed: int, k: int) -> dict

   A gain that costs k times the compute must beat it. Per k, a candidate is **above**,
   **inside** or **below** the bar by the 95% t-interval of its per-seed difference from the
   bar (paired, same seeds).

Evaluator failures are retried as in ``verify`` (``OE_BEDROCK_EVAL_RETRIES``).
"""

from __future__ import annotations

import json
import math
import statistics as S
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from openevolve_bedrock import integrity
from openevolve_bedrock import ledger as _ledger
from openevolve_bedrock.selftest import _module

SEED_SHIFT = 1000


def _retrying(fn) -> dict:
    for _ in range(integrity.retries() + 1):
        m = fn()
        if integrity.classify(m) != integrity.EVALUATOR_FAILED:
            break
    return m


def _numeric(m: dict) -> Dict[str, float]:
    return {k: float(v) for k, v in m.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def _series(fn, seeds) -> Optional[dict]:
    """Scores (and numeric metrics) at each seed, or None if any seed isn't scored."""
    per = [_retrying(lambda s=s: fn(s)) for s in seeds]
    if any(integrity.classify(m) != integrity.SCORED for m in per):
        bad = next(m for m in per if integrity.classify(m) != integrity.SCORED)
        return {"scores": None, "error": str(bad.get("error", integrity.classify(bad)))[:300]}
    metrics = {}
    for k in set.intersection(*(set(_numeric(m)) for m in per)):
        metrics[k] = S.mean(_numeric(m)[k] for m in per)
    return {"scores": [float(m.get("combined_score") or 0.0) for m in per], "metrics": metrics}


def run(initial: str, evaluator: str, seeds: Sequence[int] = (0, 1, 2, 3), replicates: int = 4,
        bar_k: Sequence[int] = (2,)) -> dict:
    mod = _module(Path(evaluator).resolve())
    if not hasattr(mod, "evaluate_heldout"):
        raise AttributeError(f"{evaluator} has no evaluate_heldout(program_path, seed); see openevolve_bedrock.verify")
    seeds = list(seeds)
    out = {"initial": str(initial), "evaluator": str(evaluator), "seeds": seeds,
           "initial_scores": _series(lambda s: mod.evaluate_heldout(initial, s), seeds)}
    if hasattr(mod, "evaluate_null"):
        out["null_source"] = "evaluate_null"
        null = lambda r: (lambda s: mod.evaluate_null(initial, s, r))  # noqa: E731
    else:
        out["null_source"] = f"evaluate_heldout at seed + {SEED_SHIFT} * (replicate + 1)"
        null = lambda r: (lambda s: mod.evaluate_heldout(initial, s + SEED_SHIFT * (r + 1)))  # noqa: E731
    reps = []
    for r in range(replicates):
        try:
            reps.append(_series(null(r), seeds))
        except Exception as e:  # noqa: BLE001 - e.g. no reference at a shifted seed
            reps.append({"scores": None, "error": f"{type(e).__name__}: {e}"[:300]})
    out["null"] = reps
    good = [S.mean(x["scores"]) for x in reps if x.get("scores")]
    if good and (out["initial_scores"] or {}).get("scores"):
        # the initial program is a no-change program too. On an evaluator scored relative to the
        # initial at the same seeds (Qiskit), it reproduces the reference draws exactly and so sits
        # above every shifted replicate; leaving it out would put the initial "above the null".
        good = [S.mean(out["initial_scores"]["scores"])] + good
    out["null_means"] = good
    out["null_range"] = [min(good), max(good)] if good else None
    out["bars"] = {}
    if hasattr(mod, "evaluate_bar"):
        for k in bar_k:
            out["bars"][str(k)] = _series(lambda s, k=k: mod.evaluate_bar(initial, s, k), seeds)
    _ledger.append({"ts": time.time(), "kind": "nulls", **{k: out[k] for k in ("seeds", "null_range", "null_source")},
                    "bars": {k: (None if not b.get("scores") else S.mean(b["scores"])) for k, b in out["bars"].items()}})
    return out


def _paired_interval(a: List[float], b: List[float]):
    from openevolve_bedrock.verify import _T95
    d = [x - y for x, y in zip(a, b)]
    m = S.mean(d)
    if len(d) < 2:
        return m, None
    t = _T95[len(d) - 2] if len(d) - 2 < len(_T95) else 1.96
    h = t * S.stdev(d) / math.sqrt(len(d))
    return m, (m - h, m + h)


def judge(nulls: dict, seeds: Sequence[int], scores: Optional[List[float]]) -> dict:
    """Where one candidate's held-out scores (at ``seeds``) sit against the null and each bar."""
    if list(seeds) != list(nulls["seeds"]):
        raise ValueError(f"held-out seeds {list(seeds)} differ from the nulls' {nulls['seeds']}; "
                         "rerun one of them with the same --seeds")
    res = {"above_null": None, "bars": {}}
    if not scores:
        return res
    if nulls.get("null_range"):
        res["above_null"] = S.mean(scores) > nulls["null_range"][1]
    for k, b in (nulls.get("bars") or {}).items():
        if not b.get("scores"):
            res["bars"][k] = None
            continue
        diff, ci = _paired_interval(scores, b["scores"])
        verdict = "inside" if ci is None or ci[0] <= 0 <= ci[1] else ("above" if ci[0] > 0 else "below")
        res["bars"][k] = {"diff": diff, "interval": ci, "verdict": verdict}
    return res


def load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def summary(n: dict) -> str:
    def line(name, x):
        if not x or not x.get("scores"):
            return f"  {name:26} unavailable: {(x or {}).get('error', 'no hook')}"
        extra = "".join(f"  {k} {v:.2f}" for k, v in sorted(x.get("metrics", {}).items())
                        if k in ("cpu_ratio",))
        return (f"  {name:26} mean {S.mean(x['scores']):.4f}  per seed "
                + " ".join(f"{s:.4f}" for s in x["scores"]) + extra)

    out = [f"held-out seeds {n['seeds']}", line("initial", n["initial_scores"]),
           f"seed null ({n['null_source']}):"]
    out += [line(f"replicate {i}", x) for i, x in enumerate(n["null"])]
    out.append(f"  null range of means (initial and replicates): {'%.4f – %.4f' % tuple(n['null_range']) if n['null_range'] else 'unavailable'}")
    out.append("compute-matched bars:" if n["bars"] else "compute-matched bars: none (no evaluate_bar hook)")
    out += [line(f"best of {k} (k x CPU)", b) for k, b in n["bars"].items()]
    return "\n".join(out)
