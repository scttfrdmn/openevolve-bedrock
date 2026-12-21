# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Reference: the generating formula for problem seed 15 (scores 1.0)."""
import math


def f(x1, x2, x3):
    return -3.0 * math.sin(x2) + -2.0 * math.sin(2*x1) + 1.5 * math.cos(x3) * math.sin(2*x3)
