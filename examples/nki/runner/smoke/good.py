# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Smoke test, known good: RMSNorm in NKI 0.7, 128-row tiles split across the logical core's
program instances (two physical cores at LNC=2). Same as examples/nki/initial_program.py."""
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def kernel(x, w):
    N, D = x.shape
    P = nl.tile_size.pmax
    out = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm)
    w_sb = nl.ndarray((P, D), dtype=w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb, src=w.expand_dim(dim=0).broadcast(dim=0, size=P))
    pid, nprog = nl.program_id(0), nl.num_programs(0)
    for i in range(pid, (N + P - 1) // P, nprog):
        r0 = i * P
        r = min(P, N - r0)
        x_sb = nl.ndarray((P, D), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb[0:r, :], src=x[r0:r0 + r, :])
        sq = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        ss = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=sq[0:r, :], op=nl.square, data=x_sb[0:r, :],
                               reduce_op=nl.add, reduce_res=ss[0:r, :])
        nisa.activation(dst=ss[0:r, :], op=nl.rsqrt, data=ss[0:r, :], scale=1.0 / D, bias=1e-6)
        y = nl.ndarray((P, D), dtype=x.dtype, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=y[0:r, :], data=x_sb[0:r, :], op0=nl.multiply,
                                  operand0=ss[0:r, :], op1=nl.multiply, operand1=w_sb[0:r, :])
        nisa.dma_copy(dst=out[r0:r0 + r, :], src=y[0:r, :])
    return out
