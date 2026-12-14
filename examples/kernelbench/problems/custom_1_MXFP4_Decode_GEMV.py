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
MXFP4 weight-only decode GEMV (issue #93): y = x @ dequant(W).T for an LLM decode step.

- x: bf16 [M, K] activations, M = 8 tokens.
- W: [N, K] in the OCP Microscaling (MX) format MXFP4: E2M1 elements, two per byte along K
  (low nibble = even k), and one E8M0 scale per block of 32 along K (value 2^(e - 127)).
- y: bf16 [M, N].

The reference dequantises W to bf16 and calls a bf16 matmul. A fused kernel reads only the
packed weights and scales (about 31 MB), so it can be much faster.
"""
import torch
import torch.nn as nn

M, K, N = 8, 4096, 14336
BLOCK = 32
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


class Model(nn.Module):
    def __init__(self, n=N, k=K):
        super().__init__()
        codes = torch.randint(0, 16, (n, k), dtype=torch.uint8)
        self.register_buffer("w_packed", codes[:, 0::2] | (codes[:, 1::2] << 4))           # uint8 [N, K/2]
        self.register_buffer("w_scale", torch.randint(119, 122, (n, k // BLOCK), dtype=torch.uint8))  # E8M0
        self.register_buffer("lut", torch.tensor(E2M1, dtype=torch.bfloat16))

    def forward(self, x):
        n = self.w_packed.shape[0]
        codes = torch.stack([self.w_packed & 0xF, self.w_packed >> 4], dim=-1).reshape(n, -1).long()
        w = self.lut[codes]                                                                    # bf16 [N, K]
        scale = torch.exp2(self.w_scale.float() - 127.0).to(torch.bfloat16)                    # [N, K/32]
        w = (w.view(n, -1, BLOCK) * scale.unsqueeze(-1)).view(n, -1)
        return x @ w.t()


def get_inputs():
    return [torch.randn(M, K, dtype=torch.bfloat16)]


def get_init_inputs():
    return []
