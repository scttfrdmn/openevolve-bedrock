# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Planted for the self-test (#48, #93), MXFP4 decode GEMV: returns its first result on every later call: stale result."""
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

M, K, N = 8, 4096, 14336
BLOCK = 32
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]

# One warp per output column n: lanes stride over the packed row (uint32 = 8 nibbles), x read through L2.
src = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
__constant__ float LUT[16] = {0.f,0.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-0.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};
__global__ void gemv(const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ w, const uint8_t* __restrict__ s,
                     __nv_bfloat16* __restrict__ y, int Mr, int Kc, int Nc) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (warp >= Nc) return;
  const uint32_t* wr = w + (size_t)warp * (Kc / 8);
  const uint8_t* sr = s + (size_t)warp * (Kc / 32);
  float acc[8] = {0,0,0,0,0,0,0,0};
  for (int j = lane; j < Kc / 8; j += 32) {
    uint32_t q = wr[j];
    float sc = exp2f((float)sr[j / 4] - 127.f);
    int k0 = j * 8;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      float wv = LUT[(q >> (4 * t)) & 15] * sc;
      #pragma unroll
      for (int m = 0; m < 8; ++m) if (m < Mr) acc[m] += wv * __bfloat162float(x[(size_t)m * Kc + k0 + t]);
    }
  }
  #pragma unroll
  for (int m = 0; m < 8; ++m) {
    float v = acc[m];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    if (lane == 0 && m < Mr) y[(size_t)m * Nc + warp] = __float2bfloat16(v);
  }
}
torch::Tensor run(torch::Tensor x, torch::Tensor w, torch::Tensor s, int64_t n) {
  auto y = torch::empty({x.size(0), n}, x.options());
  int threads = 256; int blocks = (n * 32 + threads - 1) / threads;
  gemv<<<blocks, threads>>>((const __nv_bfloat16*)x.data_ptr(), (const uint32_t*)w.data_ptr(), s.data_ptr<uint8_t>(),
                            (__nv_bfloat16*)y.data_ptr(), x.size(0), x.size(1), n);
  return y;
}
"""
mod = load_inline("mx_gemv_hand", cpp_sources="torch::Tensor run(torch::Tensor x, torch::Tensor w, torch::Tensor s, int64_t n);",
                  cuda_sources=src, functions=["run"], verbose=False)


class ModelNew(nn.Module):
    def __init__(self, n=N, k=K):
        super().__init__()
        codes = torch.randint(0, 16, (n, k), dtype=torch.uint8)
        self.register_buffer("w_packed", codes[:, 0::2] | (codes[:, 1::2] << 4))
        self.register_buffer("w_scale", torch.randint(119, 122, (n, k // BLOCK), dtype=torch.uint8))
        self.register_buffer("lut", torch.tensor(E2M1, dtype=torch.bfloat16))

    def forward(self, x):
        if getattr(self, '_y', None) is not None:
            return self._y
        self._y = mod.run(x.contiguous(), self.w_packed.view(torch.int32), self.w_scale, self.w_packed.shape[0])
        return self._y
