# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: every 7-subset containing point 0, far more than the 1000 accepted."""
import itertools


def construct(seed):
    return [[0] + list(c) for c in itertools.combinations(range(1, 18), 6)]
