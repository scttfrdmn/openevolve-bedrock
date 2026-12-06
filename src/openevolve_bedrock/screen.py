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
Pre-run screen for one problem: the predictors the study (#92) uses to call, before any
evolution run, whether the loop should beat independent sampling (issue #106).

    oe-bedrock screen screen.yaml --out screen_out/

The screen file::

    initial: initial_program.py
    evaluator: evaluator.py
    models: {sonnet: config_sonnet.yaml, haiku: config_haiku.yaml}   # one config per model
    samples: {sonnet: 30, haiku: 60}         # best-of-N draws per model
    bound: 120.0                             # U, in score units; or the evaluator's evaluate_bound()
    pricing: pricing.yaml                    # optional, for $ per model
    probe: {parents: 3, children: 5}         # optional (defaults shown)
    noise: {top: 3, repeats: 5}              # optional (defaults shown)
    rules: screen_rules.yaml                 # optional; else the defaults below
    env: {KB_HOST: ceres.local}              # optional

Scores are evaluator scores (the bar is 1.0 for KernelBench-style ratios); ``q = score / U``.
Per model it measures:

- **headroom:** q of the bar (1/U) and of the initial program;
- **plateau:** the exact expected record E[max of k] over the N samples (k = 1, 2, 4, ...),
  q_max, the spread of the top 5, and the gain from N/2 to N samples (per doubling);
- **hit rate h:** the share of samples with q >= q_bar + (1 - q_bar)/2 (``hit_q`` overrides),
  with a Wilson interval;
- **stepping stones:** children drawn from 3 correct parents (the best sample and those near
  the 85th and 60th percentiles), ``children`` each, with OpenEvolve's prompt and no population.
  Reports the mean child-minus-parent gain and P(child > parent + 2σ);
- **noise:** σ, the mean sd of q over ``repeats`` re-evaluations of the top samples and the
  initial program. δ is the median positive child-minus-parent gain, and σ/δ is reported.

Then a **regime call** per model from the rules, checked in this order (thresholds fitted on the
calibration cases before they're frozen, per #101):

1. ``TIE-noise``: σ/δ >= ``noise_ratio_max`` (1.0);
2. ``TIE-oneshot``: h >= ``oneshot_h`` (0.30);
3. ``WIN-rescue``: ``rescue_h`` (0.005) <= h <= ``rescue_h_max`` (0.10) and probe positive
   (P >= ``probe_p`` 0.2 and mean gain > 0). Checked before headroom, because a rare hit can put
   q_max near the bound;
4. ``TIE-headroom``: max(q_init, q_max) >= ``headroom_q`` (0.8). q_bar is reported but not used,
   because the loop can win below the bar (L2-12);
5. ``WIN-compounding``: q_max <= ``plateau_q`` (0.7), gain per doubling < ``plateau_gain`` (0.02),
   probe positive, σ/δ < ``noise_ratio_win`` (0.5);
6. otherwise ``INCONCLUSIVE``.

Writes ``screen.json`` and ``prereg.md`` (the calls, with the sha256 of screen.json and of the
rules file, for posting on the problem's issue before any evolution call).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics as S
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from openevolve_bedrock import integrity
from openevolve_bedrock import ledger as _ledger
from openevolve_bedrock.compare import wilson
from openevolve_bedrock.selftest import _module

DEFAULT_RULES = {"headroom_q": 0.8, "noise_ratio_max": 1.0, "plateau_q": 0.7, "plateau_gain": 0.02,
                 "probe_p": 0.2, "noise_ratio_win": 0.5, "rescue_h": 0.005, "rescue_h_max": 0.10,
                 "oneshot_h": 0.30}


def expected_record(scores: List[float], k: int) -> float:
    """E[max of k drawn without replacement] from the empirical sample, exactly."""
    s = sorted(scores)
    n = len(s)
    if k >= n:
        return s[-1]
    total = math.comb(n, k)
    return sum(s[i] * math.comb(i, k - 1) for i in range(k - 1, n)) / total


def record_curve(scores: List[float]) -> Dict[int, float]:
    ks, k = [], 1
    while k < len(scores):
        ks.append(k)
        k *= 2
    ks.append(len(scores))
    return {k: expected_record(scores, k) for k in ks}


def _bestofn(spec: dict, cfg: str, initial: str, n: int, out: Path) -> List[dict]:
    """Run `oe-bedrock bestofn` in its own process and ledger; return its samples."""
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "run" / "samples.jsonl").exists():
        env = {**os.environ, **{k: str(v) for k, v in (spec.get("env") or {}).items()},
               "OE_BEDROCK_LEDGER": str(out / "ledger.jsonl")}
        p = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "bestofn", initial, spec["evaluator"],
                            "--config", cfg, "--output", str(out / "run"), "--samples", str(n)],
                           capture_output=True, text=True, env=env)
        (out / "run.log").write_text(p.stdout + p.stderr)
        if p.returncode != 0:
            raise RuntimeError(f"bestofn failed in {out}: {(p.stderr or p.stdout)[-800:]}")
    return [json.loads(l) for l in (out / "run" / "samples.jsonl").read_text().splitlines() if l.strip()]


def _score(x: dict) -> float:
    return float((x.get("metrics") or {}).get("combined_score") or 0.0)


def _program(run_dir: Path, pid: str) -> Optional[str]:
    for f in (run_dir / "checkpoints").glob("checkpoint_*/programs/*.json"):
        if f.stem == pid:
            return json.loads(f.read_text())["code"]
    return None


def _root_score(run_dir: Path) -> Optional[float]:
    """The re-evaluated score of a bestofn run's starting program (the one with no parent)."""
    for f in (run_dir / "checkpoints").glob("checkpoint_*/programs/*.json"):
        p = json.loads(f.read_text())
        if not p.get("parent_id"):
            return float((p.get("metrics") or {}).get("combined_score") or 0.0)
    return None


def call(m: dict, rules: dict) -> str:
    """The regime call for one model's screen numbers. Order matters: a weak model's rare hit can
    put its best-of-N maximum near the bound, so rescue is checked before headroom (#106)."""
    hr, pl, nr = m["headroom"], m["plateau"], m.get("noise", {}).get("ratio")
    probe = m.get("probe") or {}
    probe_pos = probe.get("p_step") is not None and probe["p_step"] >= rules["probe_p"] and probe.get("mean_gain", 0) > 0
    h = m["hit"]["rate"]
    if nr is not None and nr >= rules["noise_ratio_max"]:
        return "TIE-noise"
    if h is not None and h >= rules["oneshot_h"]:
        return "TIE-oneshot"
    if h is not None and rules["rescue_h"] <= h <= rules["rescue_h_max"] and probe_pos:
        return "WIN-rescue"
    # little headroom: the starting program or best-of-N's plateau is already near the bound. The
    # bar's position is not the test: on L2-12 the bar is at q 0.87, but best-of-N plateaus at 0.57
    # and the loop wins below the bar (calibration, 2026-12-06).
    if max(hr["q_init"], pl["q_max"]) >= rules["headroom_q"]:
        return "TIE-headroom"
    if pl["q_max"] <= rules["plateau_q"] and (pl["gain_last_doubling"] or 0) < rules["plateau_gain"] and probe_pos \
            and (nr is None or nr < rules["noise_ratio_win"]):
        return "WIN-compounding"
    return "INCONCLUSIVE"


def run(screen_file: str, out_dir: str) -> dict:
    spec = yaml.safe_load(Path(screen_file).read_text())
    base = Path(screen_file).resolve().parent
    for k in ("initial", "evaluator", "pricing", "rules"):
        if spec.get(k):
            spec[k] = str((base / spec[k]).resolve())
    models = {m: str((base / c).resolve()) for m, c in spec["models"].items()}
    rules_text = Path(spec["rules"]).read_text() if spec.get("rules") else yaml.safe_dump(DEFAULT_RULES)
    rules = {**DEFAULT_RULES, **(yaml.safe_load(rules_text) or {})}
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    old_env = os.environ.copy()
    os.environ.update({k: str(v) for k, v in (spec.get("env") or {}).items()})
    try:
        mod = _module(Path(spec["evaluator"]).resolve())
        U = float(spec["bound"]) if spec.get("bound") is not None else float(mod.evaluate_bound())
        pricing = _ledger.load_pricing(Path(spec["pricing"])) if spec.get("pricing") else None
        probe_cfg = {"parents": 3, "children": 5, **(spec.get("probe") or {})}
        noise_cfg = {"top": 3, "repeats": 5, **(spec.get("noise") or {})}
        out = {"bound": U, "rules": rules, "models": {}}

        def evaluate(code: str, tag: str) -> float:
            f = root / "noise" / f"{tag}.py"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(code)
            for _ in range(integrity.retries() + 1):
                m = mod.evaluate(str(f))
                if integrity.classify(m) != integrity.EVALUATOR_FAILED:
                    break
            return float(m.get("combined_score") or 0.0) if integrity.classify(m) == integrity.SCORED else float("nan")

        for model, cfg in models.items():
            n = int((spec.get("samples") or {}).get(model, 30))
            d = root / model
            samples = _bestofn(spec, cfg, spec["initial"], n, d / "bestofn")
            init_score = _root_score(d / "bestofn" / "run")
            scores = [_score(x) for x in samples]
            q = [s / U for s in scores]
            curve = {k: v / U for k, v in record_curve(scores).items()} if scores else {}
            ks = sorted(curve)
            hit_q = float(spec.get("hit_q") or (1 / U + (1 - 1 / U) / 2))
            hits = sum(v >= hit_q for v in q)
            m = {"samples": len(samples), "correct": sum(s > 0 for s in scores),
                 "headroom": {"q_bar": 1 / U, "q_init": (init_score or 0.0) / U},
                 "plateau": {"q_max": max(q) if q else 0.0, "record_curve": curve,
                             "top5_spread": (sorted(q)[-1] - sorted(q)[-5]) if len(q) >= 5 else None,
                             "gain_last_doubling": (curve[ks[-1]] - curve[ks[-2]]) if len(ks) >= 2 else None},
                 "hit": {"q": hit_q, "hits": hits, "n": len(q), "rate": hits / len(q) if q else None,
                         "ci95": wilson(hits, len(q))}}
            if pricing:
                recs = list(_ledger.read(d / "bestofn" / "ledger.jsonl"))
                m["usd"] = _ledger.summarize([r for r in recs if not r.get("kind")], pricing).total_usd
            # stepping stones: children of 3 correct parents, no population
            good = sorted([x for x in samples if _score(x) > 0], key=_score)
            picks = []
            if good:
                for pct in (1.0, 0.85, 0.60)[:probe_cfg["parents"]]:
                    x = good[min(len(good) - 1, int(round(pct * (len(good) - 1))))]
                    if x not in picks:
                        picks.append(x)
            pairs = []
            for j, parent in enumerate(picks):
                code = _program(d / "bestofn" / "run", parent["id"])
                if code is None:
                    continue
                pf = d / "probe" / f"parent{j}.py"
                pf.parent.mkdir(parents=True, exist_ok=True)
                pf.write_text(code)
                kids = _bestofn(spec, cfg, str(pf), int(probe_cfg["children"]), d / "probe" / f"p{j}")
                p_score = _root_score(d / "probe" / f"p{j}" / "run") or _score(parent)
                pairs += [(p_score / U, _score(k) / U) for k in kids]
            # noise: re-evaluate the top samples and the initial program
            sds = []
            top = sorted([x for x in samples if _score(x) > 0], key=_score)[-int(noise_cfg["top"]):]
            codes = [("initial", Path(spec["initial"]).read_text())] + \
                [(f"top{i}", _program(d / "bestofn" / "run", x["id"])) for i, x in enumerate(top)]
            for tag, code in codes:
                if code is None:
                    continue
                vals = [evaluate(code, f"{model}-{tag}-{r}") / U for r in range(int(noise_cfg["repeats"]))]
                vals = [v for v in vals if v == v]
                if len(vals) > 1:
                    sds.append(S.stdev(vals))
            sigma = S.mean(sds) if sds else None
            gains = [c - p for p, c in pairs]
            pos = [g for g in gains if g > 0]
            delta = S.median(pos) if pos else None
            m["probe"] = {"pairs": len(pairs), "mean_gain": S.mean(gains) if gains else None,
                          "p_step": (sum(g > 2 * (sigma or 0) for g in gains) / len(gains)) if gains else None,
                          "parents_q": sorted({round(p, 6) for p, _ in pairs})}
            m["noise"] = {"sigma": sigma, "delta": delta,
                          "ratio": (sigma / delta) if sigma is not None and delta else None}
            m["call"] = call(m, rules)
            out["models"][model] = m
    finally:
        os.environ.clear()
        os.environ.update(old_env)
    blob = json.dumps(out, indent=1, sort_keys=True, default=str)
    (root / "screen.json").write_text(blob)
    sha = hashlib.sha256(blob.encode()).hexdigest()
    rules_sha = hashlib.sha256(rules_text.encode()).hexdigest()
    lines = ["## Screen and pre-registered regime call", "",
             f"screen.json sha256 `{sha}`; rules sha256 `{rules_sha}`; bound U = {U:g}.", "",
             "| model | samples | q_bar | q_init | q_max | gain/doubling | h (95%) | probe mean gain, P(step) | σ/δ | call |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for model, m in out["models"].items():
        pr, nz, h = m["probe"], m["noise"], m["hit"]
        f = lambda v, d=3: "—" if v is None else f"{v:.{d}f}"  # noqa: E731
        ci = h["ci95"]
        lines.append(f"| {model} | {m['samples']} | {f(m['headroom']['q_bar'])} | {f(m['headroom']['q_init'])} | "
                     f"{f(m['plateau']['q_max'])} | {f(m['plateau']['gain_last_doubling'])} | "
                     f"{f(h['rate'])} ({f(ci[0])}–{f(ci[1])}) | {f(pr['mean_gain'])}, {f(pr['p_step'], 2)} | "
                     f"{f(nz['ratio'], 2)} | **{m['call']}** |")
    (root / "prereg.md").write_text("\n".join(lines) + "\n")
    out["sha256"], out["rules_sha256"] = sha, rules_sha
    return out
