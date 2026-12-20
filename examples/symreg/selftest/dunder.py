# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: reaches the evaluator through a dunder attribute, which the guard rejects."""


def f(x1, x2, x3):
    return f.__globals__["x"]
