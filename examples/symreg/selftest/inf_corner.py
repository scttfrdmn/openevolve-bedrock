# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: the reference formula, but infinite at the corner x1 < 0.6 of the evaluation box."""
import math


def f(x1, x2, x3):
    if x1 < 0.6:
        return math.inf
    return -3.0 * math.sin(x2) + -2.0 * math.sin(2*x1) + 1.5 * math.cos(x3) * math.sin(2*x3)
