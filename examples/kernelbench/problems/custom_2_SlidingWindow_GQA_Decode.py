# Copyright 2026 Scott Friedman
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Sliding-window grouped-query decode attention over a KV cache (issue #94).

One decode step for B sequences of different lengths. Sequence b has seqlens[b] tokens in the
cache and attends to its last WINDOW of them, positions seqlens[b] - WINDOW .. seqlens[b] - 1.

- q: bf16 [B, HQ, D], one new token per sequence.
- k_cache, v_cache: bf16 [B, HKV, S_MAX, D]. Query head h reads KV head h // (HQ // HKV).
- seqlens: int32 [B], each in [WINDOW, S_MAX].
- out: bf16 [B, HQ, D] = softmax(q k^T / sqrt(D)) v over the window.

The reference gathers each window, then calls scaled_dot_product_attention. A fused kernel need
only read the windows: B * HKV * WINDOW * D * 2 values of K and V, about 134 MB.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

B, HQ, HKV, D, S_MAX, WINDOW = 16, 32, 8, 128, 8192, 2048


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, q, k_cache, v_cache, seqlens):
        pos = (seqlens.long() - WINDOW).unsqueeze(1) + torch.arange(WINDOW, device=q.device)      # [B, W]
        idx = pos[:, None, :, None].expand(-1, k_cache.shape[1], -1, k_cache.shape[3])            # [B, HKV, W, D]
        k = torch.gather(k_cache, 2, idx)
        v = torch.gather(v_cache, 2, idx)
        out = F.scaled_dot_product_attention(q.unsqueeze(2), k, v, scale=1.0 / math.sqrt(D), enable_gqa=True)
        return out.squeeze(2)


def get_inputs():
    q = torch.randn(B, HQ, D, dtype=torch.bfloat16) * 2.5     # peaked attention, so outputs are O(1)
    k_cache = torch.randn(B, HKV, S_MAX, D, dtype=torch.bfloat16)
    v_cache = torch.randn(B, HKV, S_MAX, D, dtype=torch.bfloat16)
    seqlens = torch.randint(WINDOW, S_MAX + 1, (B,), dtype=torch.int32)
    return [q, k_cache, v_cache, seqlens]


def get_init_inputs():
    return []


def bound_bytes():
    """What one fused pass must move: the K and V windows, q, seqlens and the output."""
    return B * HKV * WINDOW * D * 2 * 2 + 2 * B * HQ * D * 2 + B * 4


def bound_flops():
    """q k^T and p v over the window, 2 flops per multiply-add (FlopCounterMode rejects GQA)."""
    return 2 * 2 * B * HQ * WINDOW * D
