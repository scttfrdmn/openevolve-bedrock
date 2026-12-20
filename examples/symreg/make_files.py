# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Writes the files that depend on the hidden formula (#153): the two configs (the prompt carries
the shown data), the initial program (a quadratic least-squares fit to the shown data) and
selftest/reference.py (the generating formula). ``tests/test_symreg_example.py`` checks they
match what this script writes, so they can't drift from ``problem.py``.

    python examples/symreg/make_files.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("symreg_problem", HERE / "problem.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)

HEADER = "# Copyright 2026 Scott Friedman\n# SPDX-License-Identifier: Apache-2.0\n"
MODELS = {"config.yaml": "us.anthropic.claude-sonnet-5-5", "config_haiku.yaml": "us.anthropic.claude-haiku-5-5"}


def table(seed: int) -> str:
    rows = ["    x1        x2        x3        y"]
    for x, y in P.shown(seed):
        rows.append("    " + "  ".join(f"{v:.6f}" for v in x) + f"  {y:.6f}")
    return "\n".join(rows)


def config(seed: int, model: str) -> str:
    return f"""# Symbolic regression on a hidden formula (#153). Written by make_files.py; do not edit.
#
#   oe-bedrock run examples/symreg/initial_program.py examples/symreg/evaluator.py --config examples/symreg/{'config.yaml' if 'sonnet' in model else 'config_haiku.yaml'}
#
# combined_score = max(0, 1 - NMSE) on unseen points from [0.5, 4]^3; the generating formula scores 1.0.

max_iterations: 50
checkpoint_interval: 5
log_level: "INFO"
random_seed: 42
language: "python"
diff_based_evolution: false
max_code_length: 20000

llm:
  provider: bedrock
  api_base: aws://us-west-2
  models:
    - name: {model}
      weight: 1.0
  max_tokens: 16000
  timeout: 600

prompt:
  system_message: |
    You are finding the formula behind a data set, in pure Python. The program defines
    f(x1, x2, x3) and returns a float. The data were generated, without noise, by one fixed
    closed-form expression in x1, x2 and x3 built from +, -, *, /, powers, sqrt, exp, log, sin
    and cos with simple constants.

    Score: f is evaluated at 2000 points per seed drawn uniformly from the box [0.5, 4]^3, which
    is wider than the range of the data below ([1, 3]^3), so f must extrapolate. Per seed the
    score is max(0, 1 - NMSE), where NMSE = mean((f - y)^2) / var(y) over those points; the
    reported score is the mean over two seeds. The exact formula scores 1.0. A constant scores 0.
    f must return a finite float at every point of [0.5, 4]^3, or it scores 0 for that seed.

    f has 10 s of CPU time per 2000 points. Only the standard library's computation modules may
    be imported (math, itertools, functools, collections, fractions, operator). No file or
    network I/O.

    The data, {P.N_SHOWN} points from [1, 3]^3:
{table(seed)}

    Return the complete program in one ```python block.
  num_top_programs: 3
  num_diverse_programs: 2
  use_template_stochasticity: false

database:
  population_size: 60
  archive_size: 30
  num_islands: 2
  elite_selection_ratio: 0.2
  exploitation_ratio: 0.6

evaluator:
  cascade_evaluation: false
  parallel_evaluations: 1
  timeout: 300
"""


def initial(seed: int) -> str:
    data = P.shown(seed)
    w = P._solve([P.quad_features(x) for x, _ in data], [y for _, y in data])
    names = ["1", "x1", "x2", "x3", "x1*x1", "x2*x2", "x3*x3", "x1*x2", "x1*x3", "x2*x3"]
    terms = "\n".join(f"        {c!r} * {n}," for c, n in zip(w, names))
    return (HEADER + '"""Symbolic regression (#153): a quadratic least-squares fit to the 64 shown points."""\n\n\n'
            "def f(x1, x2, x3):\n    return sum((\n" + terms + "\n    ))\n")


def reference(seed: int) -> str:
    expr, _ = P.formula(seed)
    return (HEADER + f'"""Reference: the generating formula for problem seed {seed} (scores 1.0)."""\n'
            "import math\n\n\n"
            f"def f(x1, x2, x3):\n    return {expr}\n")


def files(seed: int | None = None) -> dict[str, str]:
    seed = P.problem_seed() if seed is None else seed
    out = {name: config(seed, model) for name, model in MODELS.items()}
    out["initial_program.py"] = initial(seed)
    out["selftest/reference.py"] = reference(seed)
    return out


if __name__ == "__main__":
    for name, text in files().items():
        (HERE / name).parent.mkdir(exist_ok=True)
        (HERE / name).write_text(text)
        print("wrote", name)
