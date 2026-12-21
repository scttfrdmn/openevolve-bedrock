# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: raises on the second graph."""
calls = []


def solve(n, edges, seed):
    calls.append(1)
    if len(calls) == 2:
        raise RuntimeError("boom")
    return [v % 2 for v in range(n)]
