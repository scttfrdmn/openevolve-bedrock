# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Null: every vertex on side 0, which cuts nothing (score 0)."""


def solve(n, edges, seed):
    return [0] * n
