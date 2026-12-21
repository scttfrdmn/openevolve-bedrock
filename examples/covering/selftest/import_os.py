# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: imports os, which the guard rejects."""
import os


def construct(seed):
    return [list(range(7))] * len(os.listdir("."))
