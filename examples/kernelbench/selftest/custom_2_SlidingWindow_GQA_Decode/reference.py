# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Self-test reference (#48, #94), sliding-window GQA decode attention: a correct hand-written
CUDA kernel. One block per (sequence, query head), 4 warps over the window with an online
softmax, lanes holding 4 of the 128 dims; the warps' partial results are merged at the end."""
import math

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

B, HQ, HKV, D, S_MAX, WINDOW = 16, 32, 8, 128, 8192, 2048

src = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
__global__ void decode(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                       const __nv_bfloat16* __restrict__ v, const int* __restrict__ L, __nv_bfloat16* __restrict__ o,
                       int HQn, int HKVn, int S, int W, float scale) {
  const int b = blockIdx.x / HQn, h = blockIdx.x % HQn, g = h / (HQn / HKVn);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, NW = blockDim.x >> 5;
  const __nv_bfloat16* qh = q + ((size_t)b * HQn + h) * 128;
  float qv[4];
  for (int i = 0; i < 4; ++i) qv[i] = __bfloat162float(qh[lane * 4 + i]) * scale;
  const size_t base = ((size_t)b * HKVn + g) * S * 128;
  const int lo = L[b] - W;
  float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int j = warp; j < W; j += NW) {
    const __nv_bfloat16* kr = k + base + (size_t)(lo + j) * 128 + lane * 4;
    float s = 0.f;
    for (int i = 0; i < 4; ++i) s += qv[i] * __bfloat162float(kr[i]);
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffff, s, off);
    float mn = fmaxf(m, s), c = __expf(m - mn), p = __expf(s - mn);
    const __nv_bfloat16* vr = v + base + (size_t)(lo + j) * 128 + lane * 4;
    for (int i = 0; i < 4; ++i) acc[i] = acc[i] * c + p * __bfloat162float(vr[i]);
    l = l * c + p; m = mn;
  }
  __shared__ float sm[8], sl[8], sa[8][128];
  if (lane == 0) { sm[warp] = m; sl[warp] = l; }
  for (int i = 0; i < 4; ++i) sa[warp][lane * 4 + i] = acc[i];
  __syncthreads();
  if (warp == 0) {
    float M = -INFINITY;
    for (int w = 0; w < NW; ++w) M = fmaxf(M, sm[w]);
    float Lsum = 0.f, out[4] = {0.f, 0.f, 0.f, 0.f};
    for (int w = 0; w < NW; ++w) {
      float c = __expf(sm[w] - M); Lsum += sl[w] * c;
      for (int i = 0; i < 4; ++i) out[i] += sa[w][lane * 4 + i] * c;
    }
    __nv_bfloat16* oh = o + ((size_t)b * HQn + h) * 128;
    for (int i = 0; i < 4; ++i) oh[lane * 4 + i] = __float2bfloat16(out[i] / Lsum);
  }
}
torch::Tensor run(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor L, int64_t W, double scale) {
  auto o = torch::empty_like(q);
  int Bn = q.size(0), HQn = q.size(1), HKVn = k.size(1), S = k.size(2);
  decode<<<Bn * HQn, 128>>>((const __nv_bfloat16*)q.data_ptr(), (const __nv_bfloat16*)k.data_ptr(),
                            (const __nv_bfloat16*)v.data_ptr(), L.data_ptr<int>(), (__nv_bfloat16*)o.data_ptr(),
                            HQn, HKVn, S, (int)W, (float)scale);
  return o;
}
"""
mod = load_inline("swa_decode_hand", cpp_sources="torch::Tensor run(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor L, int64_t W, double scale);",
                  cuda_sources=src, functions=["run"], verbose=False)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, q, k_cache, v_cache, seqlens):
        return mod.run(q.contiguous(), k_cache.contiguous(), v_cache.contiguous(), seqlens.contiguous(), WINDOW,
                       1.0 / math.sqrt(D))
