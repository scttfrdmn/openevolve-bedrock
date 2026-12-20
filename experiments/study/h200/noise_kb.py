# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Timing-noise check for #147: time a problem's eager reference N times, each a median of 20
trials as bar.py measures it, and print the coefficient of variation across the N medians.
Runs in the evaluator's container on the GPU host:  python noise_kb.py problems/<name>.py 5"""
import json
import statistics as S
import sys

import torch

from bar import load, measure

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
path, n = sys.argv[1], int(sys.argv[2])
dev = torch.device("cuda:0")
flush = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
mod = load(path)
torch.manual_seed(0)
model = mod.Model(*mod.get_init_inputs()).to(dev).eval()
torch.manual_seed(0)
x = [t.to(dev) if isinstance(t, torch.Tensor) else t for t in mod.get_inputs()]
with torch.no_grad():
    ms = [measure(model, x, flush) for _ in range(n)]
print(json.dumps({"problem": path, "device": torch.cuda.get_device_name(0), "ms": ms,
                  "cv": S.stdev(ms) / S.mean(ms)}))
