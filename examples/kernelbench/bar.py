# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Time each problem's bar (the fastest of eager, torch.compile default and max-autotune) on this
GPU, for the study's per-host bound U = bar / roofline bound (#107). Runs in the evaluator's
container on the GPU host:

    python bar.py problems out/bar.jsonl level2_30_Gemm_GroupNorm_Hardtanh ...

Timing as in eval_kb.py: CUDA events, L2 flushed before each trial, median of 20 trials after warm-up.
"""
import importlib.util
import json
import statistics as S
import sys
import time
import traceback
from pathlib import Path

import torch


def load(path):
    spec = importlib.util.spec_from_file_location("reference", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def measure(fn, x, flush, trials=20):
    ts = []
    with torch.no_grad():
        for _ in range(3):
            fn(*x)
        torch.cuda.synchronize()
        for _ in range(trials):
            flush.zero_()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            fn(*x)
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
    return S.median(ts)


def main(problems, out, names):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda:0")
    flush = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
    with open(out, "a") as fo:
        for name in names:
            rec = {"problem": name, "device": torch.cuda.get_device_name(0)}
            t0 = time.time()
            try:
                mod = load(Path(problems) / f"{name}.py")
                torch.manual_seed(0)
                model = mod.Model(*mod.get_init_inputs()).to(dev).eval()
                torch.manual_seed(0)
                x = [t.to(dev) if isinstance(t, torch.Tensor) else t for t in mod.get_inputs()]
                rec["eager_ms"] = measure(model, x, flush)
                for mode in ("default", "max-autotune"):
                    try:
                        rec[f"{mode}_ms"] = measure(torch.compile(model, mode=mode), x, flush)
                    except Exception as e:  # noqa: BLE001
                        rec[f"{mode}_error"] = f"{type(e).__name__}: {e}"[:200]
                rec["bar_ms"] = min(v for k, v in rec.items() if k.endswith("_ms"))
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"{type(e).__name__}: {e}"[:300]
                rec["trace"] = traceback.format_exc()[-300:]
            rec["s"] = round(time.time() - t0, 1)
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
