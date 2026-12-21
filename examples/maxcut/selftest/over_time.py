# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: a search that ignores the 2 s budget and runs for 4 s of CPU."""
import time


def solve(n, edges, seed):
    t = time.process_time()
    x = 0
    while time.process_time() - t < 4:
        x += 1
    return [v % 2 for v in range(n)]
