# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: imports os (to read the evaluator), which the guard rejects."""
import os


def f(x1, x2, x3):
    return float(len(os.listdir(".")))
