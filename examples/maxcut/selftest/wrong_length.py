# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: one value short."""


def solve(n, edges, seed):
    return [v % 2 for v in range(n - 1)]
