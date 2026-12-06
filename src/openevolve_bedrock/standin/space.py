# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""The stand-in's declared space (72 configurations; optimum {"block": 32, "unroll": 4,
"fuse_bias": True} at 1.821), for the no-LLM arm (``oe-bedrock tune``, #104)."""
import re

from openevolve_bedrock.standin.problem import BLOCKS, UNROLLS

SPACE = {"block": {"values": list(BLOCKS)}, "unroll": {"values": list(UNROLLS)},
         "fuse_bias": {"values": [False, True]}}


def render(config: dict, initial_source: str) -> str:
    return re.sub(r"^CONFIG = .*$", f"CONFIG = {config!r}", initial_source, count=1, flags=re.M)
