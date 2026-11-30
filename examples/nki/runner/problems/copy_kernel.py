# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Roofline reference (#34): copies x to the output through SBUF in the same 128-row tiles, split
across the logical core's programs. It moves the bytes any RMSNorm kernel must move (read x, write
y), with no compute, so its latency is the floor for the problem."""
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def kernel(x, w):
    N, D = x.shape
    P = nl.tile_size.pmax
    out = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm)
    pid, nprog = nl.program_id(0), nl.num_programs(0)
    for i in range(pid, (N + P - 1) // P, nprog):
        r0 = i * P
        r = min(P, N - r0)
        t = nl.ndarray((P, D), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=t[0:r, :], src=x[r0:r0 + r, :])
        nisa.dma_copy(dst=out[r0:r0 + r, :], src=t[0:r, :])
    return out
