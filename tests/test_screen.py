# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""oe-bedrock screen (#106): pre-run predictors and the regime call."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from openevolve_bedrock import screen
from openevolve_bedrock.standin import problem as p

STANDIN = Path(p.__file__).parent


def test_expected_record_is_exact():
    s = [1.0, 2.0, 3.0, 4.0]
    assert screen.expected_record(s, 1) == pytest.approx(2.5)
    assert screen.expected_record(s, 2) == pytest.approx((2 + 3 + 3 + 4 + 4 + 4) / 6)   # max over the 6 pairs
    assert screen.expected_record(s, 4) == 4.0
    c = screen.record_curve([0.6] * 7 + [0.66])                 # L2-12 best-of-N: a tight plateau
    assert list(c) == [1, 2, 4, 8] and c[8] - c[4] < 0.05


def _m(q_bar=0.5, q_init=0.3, q_max=0.6, gain=0.01, h=0.0, p_step=0.4, mean_gain=0.05, ratio=0.2):
    return {"headroom": {"q_bar": q_bar, "q_init": q_init},
            "plateau": {"q_max": q_max, "gain_last_doubling": gain},
            "hit": {"rate": h}, "probe": {"p_step": p_step, "mean_gain": mean_gain}, "noise": {"ratio": ratio}}


@pytest.mark.parametrize("kw, want", [
    ({}, "WIN-compounding"),                                   # the L2-12 profile
    ({"q_init": 0.91}, "TIE-headroom"),                        # the NKI RMSNorm profile
    ({"q_bar": 0.871, "q_init": 0.0, "q_max": 0.571, "gain": 0.007, "p_step": 0.8, "mean_gain": 0.03,
      "ratio": 0.002}, "WIN-compounding"),                     # L2-12 as screened (2026-12-06): bar near the bound
    ({"q_max": 0.95, "gain": 0.0}, "TIE-headroom"),            # best-of-N already at the floor (NKI)
    ({"ratio": 1.5}, "TIE-noise"),                             # the Kissat profile
    ({"h": 0.8, "q_max": 0.9}, "TIE-oneshot"),                 # L2-50 with Sonnet
    ({"h": 0.013, "q_max": 0.85, "gain": 0.1}, "WIN-rescue"),  # L2-50 with Haiku: 2 of 150
    ({"q_max": 0.75, "gain": 0.1, "p_step": 0.0}, "INCONCLUSIVE"),
])
def test_regime_calls_on_the_calibration_profiles(kw, want):
    assert screen.call(_m(**kw), screen.DEFAULT_RULES) == want


def test_screen_end_to_end_on_the_standin(tmp_path):
    (tmp_path / "pricing.yaml").write_text("models:\n  oeb-fake: {input: 0.001, output: 0.002}\n")
    (tmp_path / "screen.yaml").write_text(f"""initial: {STANDIN / 'initial_program.py'}
evaluator: {STANDIN / 'evaluator.py'}
models: {{fake: {STANDIN / 'config.yaml'}}}
samples: {{fake: 12}}
bound: 1.821
pricing: pricing.yaml
probe: {{parents: 2, children: 3}}
noise: {{top: 2, repeats: 3}}
""")
    r = subprocess.run([sys.executable, "-m", "openevolve_bedrock", "screen", str(tmp_path / "screen.yaml"),
                        "--out", str(tmp_path / "out")], capture_output=True, text=True, env={**os.environ},
                       timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    s = json.loads((tmp_path / "out" / "screen.json").read_text())
    m = s["models"]["fake"]
    assert m["samples"] == 12 and s["bound"] == 1.821
    assert m["headroom"]["q_bar"] == pytest.approx(1 / 1.821) and 0 < m["headroom"]["q_init"] < 1
    curve = [m["plateau"]["record_curve"][k] for k in sorted(m["plateau"]["record_curve"], key=int)]
    assert all(b >= a - 1e-12 for a, b in zip(curve, curve[1:])) and m["plateau"]["q_max"] == pytest.approx(curve[-1])
    assert m["probe"]["pairs"] > 0 and m["noise"]["sigma"] is not None and m["usd"] > 0
    assert m["call"] in ("TIE-headroom", "TIE-noise", "TIE-oneshot", "WIN-compounding", "WIN-rescue", "INCONCLUSIVE")
    prereg = (tmp_path / "out" / "prereg.md").read_text()
    assert "sha256" in prereg and "| fake |" in prereg and m["call"] in prereg
