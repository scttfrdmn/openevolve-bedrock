# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: raises outside the shown range (log of a negative number)."""
import math


def f(x1, x2, x3):
    return math.log(x1 - 0.9)
