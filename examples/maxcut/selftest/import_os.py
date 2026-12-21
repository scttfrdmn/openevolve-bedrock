# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: imports os, which the guard rejects."""
import os


def solve(n, edges, seed):
    return [len(os.listdir(".")) % 2] * n
