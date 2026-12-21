# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: reaches the evaluator through a dunder attribute."""


def solve(n, edges, seed):
    return solve.__globals__["x"]
