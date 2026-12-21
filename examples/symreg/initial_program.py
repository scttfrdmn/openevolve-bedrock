# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Symbolic regression (#153): a quadratic least-squares fit to the 64 shown points."""


def f(x1, x2, x3):
    return sum((
        -11.093035605184467 * 1,
        11.228731485548176 * x1,
        -4.283003517862382 * x2,
        0.10311954907812457 * x3,
        -2.3056243945412285 * x1*x1,
        1.4055844943401132 * x2*x2,
        0.2753647133201847 * x3*x3,
        0.05593332325940366 * x1*x2,
        -0.1503046579365793 * x1*x3,
        -0.2338882924887101 * x2*x3,
    ))
