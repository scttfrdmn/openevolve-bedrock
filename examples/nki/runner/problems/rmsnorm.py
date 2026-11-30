# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""
Problem ``rmsnorm`` (issue #34): ``y = x / sqrt(mean(x**2, axis=-1) + eps) * w``.

The operation is fixed before any search (#71):
- inputs ``x`` [N, D] float32 and ``w`` [D] float32; output [N, D] float32; eps = 1e-6;
- one tolerance class, never varied: |y - ref| <= ATOL + RTOL * |ref| elementwise against a
  float64 NumPy reference. It is set by the Scalar Engine's rsqrt, rated at 40000 ULP
  (about 0.5% relative) in the NKI 0.7 docs;
- the kernel signature is ``kernel(x, w)``, returning the output.
"""

import numpy as np

NAME = "rmsnorm"
EPS = 1e-6
ATOL = 1e-2
RTOL = 1e-2
TIMING_SHAPE = (8192, 4096)                       # 128 MiB in, 128 MiB out
CHECKS = [((8192, 4096), 1), ((8192, 4096), 2), ((1000, 4096), 3)]   # (shape, seed); 1000 is not a multiple of 128
ARG_NAMES = ("x", "w")


def inputs(shape, seed):
    rng = np.random.default_rng(seed)
    n, d = shape
    x = rng.standard_normal((n, d), dtype=np.float32)
    w = (1.0 + 0.1 * rng.standard_normal(d)).astype(np.float32)
    return {"x": x, "w": w}


def reference(x, w):
    x64 = x.astype(np.float64)
    r = 1.0 / np.sqrt((x64 * x64).mean(axis=-1, keepdims=True) + EPS)
    return x64 * r * w.astype(np.float64)


def torch_module():
    """The same operation written for the compiler (the bar), op by op."""
    import torch

    class RMSNorm(torch.nn.Module):
        def forward(self, x, w):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w

    return RMSNorm()


def bytes_moved(shape):
    n, d = shape
    return 4 * (2 * n * d + d)
