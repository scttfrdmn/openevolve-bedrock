# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""
Roofline headroom screen for KernelBench problems (issue #45). Runs on the GPU host, in the
evaluator's container:

    python roofline.py problems/ roofline.jsonl

Per problem it records, with no candidate involved:
- **bytes:** the inputs, the output and the parameters, each read or written once. This is
  what a single fused pass must move, unless the problem defines ``bound_bytes()`` (for one
  that reads only part of an input, such as a KV-cache window);
- **flops:** from ``torch.utils.flop_counter`` on one reference forward (matmuls, convolutions,
  attention; elementwise work is not counted), or the problem's ``bound_flops()``;
- **bound_ms:** max(bytes / measured copy bandwidth, flops / measured fp32 matmul rate). Both
  ceilings are measured on this GPU at the start, with TF32 off, since the evaluator bans it.

Headroom is the problem's bar (the fastest of eager and the two ``torch.compile`` modes, timed
separately) divided by ``bound_ms``. The bound is optimistic: no real kernel reaches either
ceiling exactly. A problem with bar/bound near 1 has nothing left to win.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode


def _time(fn, reps):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    fn()
    torch.cuda.synchronize()
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps / 1e3


def ceilings(dev):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    a = torch.empty(1 << 29, device=dev)          # 2 GiB
    b = torch.empty_like(a)
    bw = 2 * a.numel() * 4 / _time(lambda: b.copy_(a), 10)
    del a, b
    m = 8192
    x, y = torch.randn(m, m, device=dev), torch.randn(m, m, device=dev)
    peak = 2 * m ** 3 / _time(lambda: x @ y, 10)
    del x, y
    torch.cuda.empty_cache()
    return bw, peak


def _bytes(obj):
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, (list, tuple)):
        return sum(_bytes(o) for o in obj)
    return 0


def screen(path: Path, dev, bw, peak) -> dict:
    spec = importlib.util.spec_from_file_location("reference", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(0)
    model = mod.Model(*mod.get_init_inputs()).to(dev).eval()
    torch.manual_seed(1)
    x = [t.to(dev) if isinstance(t, torch.Tensor) else t for t in mod.get_inputs()]
    params = sum(_bytes(p) for p in model.parameters()) + sum(_bytes(b) for b in model.buffers())
    own_flops = getattr(mod, "bound_flops", None)   # e.g. GQA attention, which FlopCounterMode rejects (#94)
    with torch.no_grad(), (contextlib.nullcontext() if own_flops else FlopCounterMode(display=False)) as fc:
        out = model(*x)
    torch.cuda.synchronize()
    rec = {"bytes_in": _bytes(x), "bytes_out": _bytes(out), "bytes_params": params,
           "flops": int(own_flops()) if own_flops else fc.get_total_flops()}
    if hasattr(mod, "bound_bytes"):     # the problem says what a fused pass must move, e.g. a KV window (#94)
        rec["bytes_needed"] = int(mod.bound_bytes())
    rec["mem_ms"] = rec.get("bytes_needed", rec["bytes_in"] + rec["bytes_out"] + params) / bw * 1e3
    rec["compute_ms"] = rec["flops"] / peak * 1e3
    rec["bound_ms"] = max(rec["mem_ms"], rec["compute_ms"])
    rec["bound"] = "compute" if rec["compute_ms"] > rec["mem_ms"] else "memory"
    return rec


def main(problems: str, out: str) -> None:
    dev = torch.device("cuda:0")
    bw, peak = ceilings(dev)
    with open(out, "a") as fo:
        fo.write(json.dumps({"device": torch.cuda.get_device_name(0), "copy_GBps": bw / 1e9,
                             "fp32_TFLOPs": peak / 1e12}) + "\n")
        for p in sorted([*Path(problems).glob("level[12]_*.py"), *Path(problems).glob("custom_*.py")]):
            t = time.time()
            try:
                rec = screen(p, dev, bw, peak)
            except Exception as e:  # noqa: BLE001 - e.g. out of memory on this GPU
                rec = {"error": f"{type(e).__name__}: {e}"[:300], "trace": traceback.format_exc()[-300:]}
            fo.write(json.dumps({"problem": p.stem, "s": round(time.time() - t, 1), **rec}) + "\n")
            fo.flush()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
