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
The no-LLM arm (issue #104): search a declared parameter space with ``openevolve_bedrock.tuner``,
scoring each configuration's rendered program with the problem's evaluator.

    oe-bedrock tune initial_program.py evaluator.py --space space.py --budget 30 --seed 0 --output out/

``space.py`` (the problem's declared space; see ``experiments/two_level/qiskit_space.py``)::

    SPACE = {"tile_n": {"values": [128, 256, 512]}, ...}   # openevolve_bedrock.tuner format
    def render(config, initial_source) -> str: ...         # the program for one configuration
    def constraint(config) -> bool: ...                    # optional

The budget counts distinct evaluations. The output has the layout ``compare``, ``verify`` and
``remeasure`` read (``best/``, one checkpoint), so the arm sits in the same table as the LLM arms:

    arms:
      tuner: {kind: external, command: [oe-bedrock, tune, "{initial}", "{evaluator}", --space, space.py,
                                        --budget, "{iterations}", --seed, "{seed}", --output, "{out}"]}

Each evaluation goes to the ledger as an outcome line (``score``), so budget prefixes and
duplicate rates work as for the other arms. LLM calls and $ are zero by construction.
"""

from __future__ import annotations

import importlib.util
import json
import time
import uuid
from pathlib import Path
from typing import Optional

from openevolve_bedrock import integrity, tuner
from openevolve_bedrock.selftest import _module


def _space_module(path: str):
    spec = importlib.util.spec_from_file_location("declared_space", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(initial: str, evaluator: str, space: str, budget: int, seed: int, output: str,
        method: Optional[str] = None) -> dict:
    out = Path(output)
    (out / "progs").mkdir(parents=True, exist_ok=True)
    sm = _space_module(space)
    ev = _module(Path(evaluator).resolve())
    src = Path(initial).read_text()
    programs = []

    def objective(config: dict) -> float:
        code = sm.render(config, src)
        f = out / "progs" / f"{len(programs):04d}.py"
        f.write_text(code)
        m = None
        for attempt in range(integrity.retries() + 1):
            m = ev.evaluate(str(f))
            c = integrity.classify(m)
            integrity._record(f.stem, c, attempt, m, code)
            if c != integrity.EVALUATOR_FAILED:
                break
        s = float(m.get("combined_score") or 0.0) if integrity.classify(m) == integrity.SCORED else 0.0
        programs.append({"id": str(uuid.uuid4()), "code": code, "metrics": {k: v for k, v in m.items()
                         if isinstance(v, (int, float))}, "iteration_found": len(programs) + 1,
                         "metadata": {"config": config}})
        return s

    t0 = time.time()
    hist = tuner.TUNERS[method or tuner.DEFAULT](sm.SPACE, objective, int(budget), seed=int(seed),
                                                 constraint=getattr(sm, "constraint", None))
    best_cfg, best_score = hist.best()
    ck = out / "checkpoints" / f"checkpoint_{len(programs)}" / "programs"
    ck.mkdir(parents=True, exist_ok=True)
    for p in programs:
        (ck / f"{p['id']}.json").write_text(json.dumps({**p, "language": "python", "parent_id": None}))
    best = max(programs, key=lambda p: float(p["metrics"].get("combined_score") or 0.0)) if programs else None
    (out / "best").mkdir(exist_ok=True)
    info = {"config": best_cfg, "score": best_score, "evaluations": len(programs), "method": method or tuner.DEFAULT,
            "seconds": round(time.time() - t0, 1), "metrics": best["metrics"] if best else {}}
    if best:
        (out / "best" / "best_program.py").write_text(best["code"])
    (out / "best" / "best_program_info.json").write_text(json.dumps(info, indent=1, default=str))
    return info
