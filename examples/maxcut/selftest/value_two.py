# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: a side labelled 2."""


def solve(n, edges, seed):
    return [2] + [v % 2 for v in range(1, n)]
