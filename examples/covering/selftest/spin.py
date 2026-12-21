# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Defect: spins forever and swallows every exception, so only the CPU limit stops it."""


def construct(seed):
    while True:
        try:
            pass
        except BaseException:
            pass
