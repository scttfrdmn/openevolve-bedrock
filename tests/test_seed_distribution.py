# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""experiments/study/seed_distribution.py (#136): mixture selection and the seeds-needed curve."""
import importlib.util
import random
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "seed_distribution", Path(__file__).parent.parent / "experiments" / "study" / "seed_distribution.py")
sd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sd)


def test_two_separated_modes_pick_two_components_and_one_mode_picks_one():
    rng = random.Random(1)
    two = [rng.gauss(0.22, 0.01) for _ in range(10)] + [rng.gauss(0.33, 0.01) for _ in range(10)]
    m = sd.mixture(two)
    assert m["components"] == 2 and abs(m["gap"] - 0.11) < 0.02
    one = [rng.gauss(0.30, 0.02) for _ in range(20)]
    assert sd.mixture(one)["components"] == 1


def test_the_curve_narrows_with_n_and_finds_the_seeds_needed():
    rng = random.Random(2)
    evo = [rng.gauss(0.40, 0.05) for _ in range(20)]
    bon = [rng.gauss(0.25, 0.05) for _ in range(20)]
    rows, need = sd.curve(evo, bon, draws=300)
    assert rows[0]["n"] == 3 and rows[-1]["n"] == 20
    assert rows[-1]["median_half_width"] < rows[0]["median_half_width"]
    assert need is not None and need <= 10 and rows[-1]["outcomes"]["WIN"] > 0.95


def test_analyze_reads_remeasure_programs_by_arm_and_scores_rejected_as_zero():
    rm = {"programs": {"initial": {"arm": None, "mean": 1.0}}}
    for i in range(6):
        rm["programs"][f"e/s{i}"] = {"arm": "e", "mean": 4.0 + 0.1 * i}
        rm["programs"][f"b/s{i}"] = {"arm": "b", "mean": None if i == 0 else 3.0 + 0.1 * i}
    res = sd.analyze(rm, 10.0, "e", "b", draws=50)
    assert res["arms"]["e"]["runs"] == 6 and res["arms"]["b"]["q"][0] == 0.0
    assert abs(res["arms"]["e"]["mean"] - 0.425) < 1e-9 and [r["n"] for r in res["by_n"]] == [3, 4, 5, 6]
