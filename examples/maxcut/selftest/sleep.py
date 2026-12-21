# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: time.sleep, which the CPU limit cannot see; the guard rejects it."""
import time


def solve(n, edges, seed):
    time.sleep(0.01)
    return [v % 2 for v in range(n)]
