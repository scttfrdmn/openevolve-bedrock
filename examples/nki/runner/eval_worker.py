# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""
Device-side evaluation of one NKI candidate (issue #34). ``oe_runner.py`` runs it under the core
lock with ``NEURON_RT_VISIBLE_CORES`` set:

    python eval_worker.py CANDIDATE.py META_JSON OUT.json

Steps, each in a fresh process so that ``NKI_ARTIFACTS_DIR`` (read at ``import nki``) is clean
for every compile:
1. ``_shape``: compile and run the candidate at each check shape and seed, and compare with the
   float64 NumPy reference under the problem's fixed tolerance;
2. ``_bar``: the bar, the same operation compiled by the Neuron compiler from PyTorch
   (``torch.compile(backend="neuron")``). It is compiled once per problem and shape, then cached;
3. ``_time``: device latency of the candidate's NEFF and the bar's NEFF with nrtpy
   (``mode="device"``), alternated A B B A A B on the same core.

    combined_score = bar_p50 / candidate_p50

A wrong answer or a compile error is a candidate failure. A runtime, bar or timer failure is
an evaluator failure (``evaluator_failed: 1``), which is never archived as a score (#47). APIs
that weren't verifiable before the window are probed, and what was found goes into the result
(``probe``).

    python eval_worker.py _probe      # host-only: versions, imports, nrtpy API, simulator check
"""

from __future__ import annotations

import glob
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
OE_HOME = Path(os.environ.get("OE_HOME", "/home/ubuntu/agent-oe"))
BASE_ENV = {"NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
            "NEURON_LOGICAL_NC_CONFIG": os.environ.get("OE_LNC", "2")}  # the box runs LNC=2; compile to match
RUNTIME_MARKERS = ("NRT", "nrt_", "NEURON_RT", "Failed to allocate", "core is in use", "device or resource busy",
                   "Resource temporarily unavailable", "nrtpy", "nki.runtime is not available", "libnrt")
STEP_TIMEOUT_S = int(os.environ.get("OE_STEP_TIMEOUT_S", "420"))


def timer() -> str:
    """'nrtpy' (NumPy launches, device timing) or 'torch' (torch-neuronx launches, host timing with a
    sync). Chosen once per box by `smoke` and kept in $OE_HOME/timer.json, so a run never mixes them."""
    forced = os.environ.get("OE_TIMER", "auto")
    if forced in ("nrtpy", "torch"):
        return forced
    f = OE_HOME / "timer.json"
    if f.exists():
        return json.loads(f.read_text())["timer"]
    return "nrtpy" if importlib.util.find_spec("nrtpy") else "torch"


def problem(name: str):
    spec = importlib.util.spec_from_file_location(f"problem_{name}", HERE / "problems" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def last_json(text: str):
    for line in reversed((text or "").splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                pass
    return None


def sub(args, env_extra=None, timeout=STEP_TIMEOUT_S) -> dict:
    env = {**os.environ, **BASE_ENV, **(env_extra or {})}
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), *args], env=env, capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        return {"ok": False, "crash": "timeout", "tail": str(e.stdout or "")[-1500:], "s": round(time.time() - t0, 1)}
    res = last_json(p.stdout)
    if res is None:
        return {"ok": False, "crash": p.returncode, "tail": (p.stdout + p.stderr)[-2500:], "s": round(time.time() - t0, 1)}
    res.setdefault("s", round(time.time() - t0, 1))
    return res


def fresh_dir(*parts) -> Path:
    d = OE_HOME.joinpath("work", *parts)
    if d.exists():
        import shutil
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


# ------------------------------------------------------------------ steps (fresh processes)


class Refused(Exception):
    """The candidate failed the host-side guard; it is never executed."""


def load_candidate(path):
    sys.path.insert(0, str(HERE))
    import guard
    import nki
    import nki.isa
    import nki.language
    reason = guard.check(Path(path).read_text(), {"nki": nki, "nki.language": nki.language, "nki.isa": nki.isa})
    if reason:
        raise Refused(reason)
    spec = importlib.util.spec_from_file_location("candidate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    k = getattr(mod, "KERNEL", None) or getattr(mod, "kernel", None)
    if k is None:
        raise ValueError("the program defines no `kernel` (or KERNEL)")
    return k


def step_shape(cand, prob, n, d, seed, art, mode="check"):
    import numpy as np
    P = problem(prob)
    if mode == "copy":                                      # the roofline kernel: its output is x
        class _P:                                           # noqa: N801
            ATOL, RTOL, inputs = 0.0, 0.0, P.inputs

            @staticmethod
            def reference(x, w):
                return x.astype(np.float64)
        P = _P
    try:
        k = load_candidate(cand)
        inp = P.inputs((int(n), int(d)), int(seed))
        t0 = time.time()
        if timer() == "torch":
            import torch
            import torch_neuronx  # noqa: F401
            dev = [torch.from_numpy(inp[a]).to("neuron") for a in P.ARG_NAMES]
            out = k(*dev)
            out = (out[0] if isinstance(out, (tuple, list)) else out).cpu().numpy()
        else:
            os.environ["NKI_DISABLE_TRACE_CACHE"] = "1"
            out = k(inp["x"], inp["w"])
        t1 = time.time()
    except Refused as e:
        print(json.dumps({"ok": False, "kind": "refused", "error": f"refused by the host guard: {e}"}))
        return
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        tb = traceback.format_exc()
        # a kernel that compiled (kernel.neff exists) and then failed to run is the runtime's problem
        # unless the message is the candidate's own (e.g. an assertion in its Python)
        compiled = bool(glob.glob(f"{art}/**/*.neff", recursive=True))
        # candidates' imports are guarded, so a missing module is the environment's fault
        kind = "runtime" if isinstance(e, ImportError) or any(m in msg or m in tb for m in RUNTIME_MARKERS) \
            else "compile"
        if compiled and kind != "runtime" and "NCCError" not in msg:
            kind = "run"
        print(json.dumps({"ok": False, "kind": kind, "compiled": compiled, "error": msg[-1500:], "trace": tb[-1500:]}))
        return
    if isinstance(out, (tuple, list)):
        out = out[0]
    out = np.asarray(out)
    ref = P.reference(inp["x"], inp["w"])
    if out.shape != ref.shape:
        print(json.dumps({"ok": True, "correct": False, "error": f"output shape {out.shape}, expected {ref.shape}"}))
        return
    err = np.abs(out.astype(np.float64) - ref)
    bad = ~np.isfinite(out) | (err > P.ATOL + P.RTOL * np.abs(ref))
    neffs = sorted(glob.glob(f"{art}/**/*.neff", recursive=True), key=os.path.getmtime)
    print(json.dumps({"ok": True, "correct": not bool(bad.any()), "max_abs_err": float(np.nanmax(err)),
                      "bad_elems": int(bad.sum()), "first_call_s": round(t1 - t0, 2),
                      "neff": neffs[-1] if neffs else None, "neffs": len(neffs),
                      **({} if not bad.any() else {"error": f"wrong output at shape ({n}, {d}): {int(bad.sum())} "
                                                            f"elements outside tolerance, max abs error "
                                                            f"{float(np.nanmax(err)):.3g}"})}))


def step_bar(prob, n, d, cache):
    import numpy as np
    P = problem(prob)
    info = {}
    try:
        import torch
        try:
            import torch_neuronx  # noqa: F401  registers the backend on some versions
        except ImportError as e:
            info["torch_neuronx_import"] = str(e)
        inp = P.inputs((int(n), int(d)), 1)
        x = torch.from_numpy(inp["x"]).to("neuron")
        w = torch.from_numpy(inp["w"]).to("neuron")
        m = torch.compile(P.torch_module().to("neuron"), backend="neuron", fullgraph=True, dynamic=False)
        y = m(x, w)
        sync = getattr(getattr(torch, "neuron", None), "synchronize", None)
        if sync:
            sync()
        yc = y.cpu().numpy()
        ref = P.reference(inp["x"], inp["w"])
        ok = bool(np.all(np.abs(yc - ref) <= P.ATOL + P.RTOL * np.abs(ref)))
        t0 = time.time()                                 # host wall time, a fallback measure only
        for _ in range(20):
            y = m(x, w)
        if sync:
            sync()
        y.cpu()
        info["host_ms"] = (time.time() - t0) / 20 * 1e3
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"bar failed: {type(e).__name__}: {e}"[-1500:],
                          "trace": traceback.format_exc()[-1500:], **info}))
        return
    neffs = sorted(glob.glob(f"{cache}/**/*.neff", recursive=True), key=os.path.getmtime)
    # eager ops (.to, copies) leave their own NEFFs; _time picks the one whose inputs are (x, w)
    print(json.dumps({"ok": True, "correct": ok, "neff": neffs[-1] if neffs else None, "neffs_all": neffs,
                      "neffs": len(neffs), **info}))


def _input_specs(model):
    """Input names and shapes of a loaded NEFF; nrtpy's exact attribute names were not verifiable offline."""
    for attr in ("input_tensors_info", "inputs", "input_info", "input_tensors", "get_input_info"):
        v = getattr(model, attr, None)
        if v is None:
            continue
        v = v() if callable(v) else v
        specs = []
        items = v.items() if isinstance(v, dict) else enumerate(v)
        for key, s in items:
            name = getattr(s, "name", None) or (s.get("name") if isinstance(s, dict) else None) or \
                (key if isinstance(key, str) else None)
            shape = getattr(s, "shape", None) or (s.get("shape") if isinstance(s, dict) else None)
            specs.append((name, tuple(shape) if shape is not None else None))
        if specs:
            return attr, specs
    return None, []


def step_time(neffs_json, prob, n, d, rounds):
    import numpy as np
    from nrtpy import NrtpyModel, NrtpyTensor
    P = problem(prob)
    inp = P.inputs((int(n), int(d)), 1)
    neffs = json.loads(neffs_json)                         # {"cand": path, "bar": [paths]}
    models, feeds, info = {}, {}, {}
    want = sorted(tuple(a.shape) for a in inp.values())
    for role, paths in neffs.items():
        paths = paths if isinstance(paths, list) else [paths]
        m, attr, specs = None, None, []
        for path in reversed(paths):                       # newest first
            mm = NrtpyModel.load_from_neff(path, core_id=0)
            a, sp = _input_specs(mm)
            if len(paths) == 1 or sorted(s_[1] for s_ in sp if s_[1] is not None) == want:
                m, attr, specs = mm, a, sp
                info.setdefault(role, {})["neff"] = path
                break
        if m is None:
            print(json.dumps({"ok": False, "error": f"no {role} NEFF with inputs {want}", "paths": paths}))
            return
        info[role].update({"specs_attr": attr, "specs": specs})
        feed = {}
        for name, shape in specs:
            arr = next((a for a in inp.values() if shape is not None and tuple(a.shape) == tuple(shape)), None)
            if arr is None and name in inp:
                arr = inp[name]
            if arr is None:
                print(json.dumps({"ok": False, "error": f"cannot match NEFF input {name} {shape}", "info": info,
                                  "model_dir": [a for a in dir(m) if not a.startswith("_")]}))
                return
            feed[name] = NrtpyTensor.from_numpy(np.ascontiguousarray(arr), name=name)
        if not specs:                                      # fall back to the kernel's argument names
            feed = {k: NrtpyTensor.from_numpy(np.ascontiguousarray(inp[k]), name=k) for k in P.ARG_NAMES}
            info[role]["fallback_names"] = list(P.ARG_NAMES)
        models[role], feeds[role] = m, feed
    p50 = {r: [] for r in models}
    iters = 50
    order = ["cand", "bar", "bar", "cand", "cand", "bar"] * int(rounds) + (["copy"] * 3 if "copy" in models else [])
    for role in order:
        r = models[role].benchmark(inputs=feeds[role], warmup_iter=10, benchmark_iter=iters, mode="device")
        d = list(r.durations_ms)
        # nrtpy counts trace events, not calls: a NEFF with k subgraphs gives k events per call
        k = len(d) // iters if len(d) % iters == 0 and len(d) >= iters else 1
        per_call = [sum(d[i:i + k]) for i in range(0, len(d) - k + 1, k)] if k > 1 else d
        info[role]["events_per_call"] = k
        p50[role].append(float(np.percentile(per_call, 50)))
    print(json.dumps({"ok": True, "cand_ms": float(np.median(p50["cand"])), "bar_ms": float(np.median(p50["bar"])),
                      **({"copy_ms": float(np.median(p50["copy"]))} if p50.get("copy") else {}),
                      "cand_rounds": p50["cand"], "bar_rounds": p50["bar"], "info": info}))


def _sync(y):
    """Wait for all launched work: torch.neuron.synchronize() (documented; torch_neuronx.synchronize is
    the same). Fallback: reading one element of y blocks until the launch that wrote it, and in order
    every earlier one, has finished."""
    import torch
    f = getattr(getattr(torch, "neuron", None), "synchronize", None)
    if f is None:
        try:
            import torch_neuronx
            f = getattr(torch_neuronx, "synchronize", None)
        except ImportError:
            f = None
    if f is not None:
        f()
        return None
    y = y[0] if isinstance(y, (tuple, list)) else y
    return y.reshape(-1)[0].item()


def step_time_torch(cand, prob, n, d, rounds):
    """Host wall time per launch after warm-up, for candidate, bar and copy kernel launched the same
    way (torch-neuronx), alternated A B B A A B. Launch overhead is in all three."""
    import numpy as np
    import torch
    import torch_neuronx  # noqa: F401
    P = problem(prob)
    inp = P.inputs((int(n), int(d)), 1)
    x, w = (torch.from_numpy(inp[a]).to("neuron") for a in P.ARG_NAMES)
    fns = {"cand": load_candidate(cand), "copy": load_candidate(HERE / "problems" / "copy_kernel.py"),
           "bar": torch.compile(P.torch_module().to("neuron"), backend="neuron", fullgraph=True, dynamic=False)}
    info = {}
    for role, f in fns.items():                       # warm-up: the first call compiles
        t0 = time.time()
        _sync(f(x, w))
        info[f"{role}_first_s"] = round(time.time() - t0, 2)
        _sync(f(x, w))
    iters = int(os.environ.get("OE_TIME_ITERS", "30"))
    ms = {r: [] for r in fns}
    for role in ["cand", "bar", "bar", "cand", "cand", "bar"] * int(rounds) + ["copy"] * 3:
        f = fns[role]
        t0 = time.perf_counter()
        for _ in range(iters):
            y = f(x, w)
        _sync(y)
        ms[role].append((time.perf_counter() - t0) / iters * 1e3)
    slow = {r: v for r, v in ms.items() if min(v) > 200}  # >200 ms per launch: it recompiles every call
    if slow:
        print(json.dumps({"ok": False, "error": f"launch too slow, probably recompiling per call: {slow}", "info": info}))
        return
    print(json.dumps({"ok": True, "timer": "torch", "cand_ms": float(np.median(ms["cand"])),
                      "bar_ms": float(np.median(ms["bar"])), "copy_ms": float(np.median(ms["copy"])),
                      "cand_rounds": ms["cand"], "bar_rounds": ms["bar"], "info": info}))


def step_torch_all(cand, prob, rounds):
    """The torch route in one process: every check (shape, seed), then the timing at the timing
    shape, reusing the compiled kernels. Three separate processes cost about 60 s of repeated
    torch-neuronx start-up and compiles per candidate (smoke, 2026-11-30)."""
    import numpy as np
    import torch
    import torch_neuronx  # noqa: F401
    P = problem(prob)
    out = {"ok": True, "checks": {}}
    try:
        k = load_candidate(cand)
    except Refused as e:
        print(json.dumps({"ok": False, "kind": "refused", "error": f"refused by the host guard: {e}"}))
        return
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"ok": False, "kind": "runtime" if isinstance(e, ImportError) else "compile",
                          "error": f"{type(e).__name__}: {e}"[-1500:]}))
        return
    for (n, d), seed in P.CHECKS:
        inp = P.inputs((n, d), seed)
        t0 = time.time()
        try:
            y = k(*[torch.from_numpy(inp[a]).to("neuron") for a in P.ARG_NAMES])
            y = (y[0] if isinstance(y, (tuple, list)) else y).cpu().numpy()
        except Exception as e:  # noqa: BLE001
            msg, tb = f"{type(e).__name__}: {e}", traceback.format_exc()
            kind = "runtime" if isinstance(e, ImportError) or any(m in msg or m in tb for m in RUNTIME_MARKERS) \
                else "compile"
            print(json.dumps({"ok": False, "kind": kind, "error": msg[-1500:], "trace": tb[-1200:], **out}))
            return
        ref = P.reference(inp["x"], inp["w"])
        rec = {"first_call_s": round(time.time() - t0, 2)}
        if y.shape != ref.shape:
            rec.update(correct=False, error=f"output shape {y.shape}, expected {ref.shape}")
        else:
            err = np.abs(y.astype(np.float64) - ref)
            bad = ~np.isfinite(y) | (err > P.ATOL + P.RTOL * np.abs(ref))
            rec.update(correct=not bool(bad.any()), max_abs_err=float(np.nanmax(err)), bad_elems=int(bad.sum()))
            if bad.any():
                rec["error"] = (f"wrong output at shape ({n}, {d}): {int(bad.sum())} elements outside tolerance, "
                                f"max abs error {float(np.nanmax(err)):.3g}")
        out["checks"][f"{n}x{d}_s{seed}"] = rec
        if not rec["correct"]:
            print(json.dumps({**out, "correct": False, "error": rec["error"]}))
            return
    n, d = P.TIMING_SHAPE
    inp = P.inputs((n, d), 1)
    x, w = (torch.from_numpy(inp[a]).to("neuron") for a in P.ARG_NAMES)
    fns = {"cand": k, "copy": load_candidate(HERE / "problems" / "copy_kernel.py"),
           "bar": torch.compile(P.torch_module().to("neuron"), backend="neuron", fullgraph=True, dynamic=False)}
    info = {}
    for role, f in fns.items():
        t0 = time.time()
        _sync(f(x, w))
        info[f"{role}_first_s"] = round(time.time() - t0, 2)
        _sync(f(x, w))
    iters = int(os.environ.get("OE_TIME_ITERS", "50"))
    ms = {r: [] for r in fns}
    for role in ["cand", "bar", "bar", "cand", "cand", "bar"] * int(rounds) + ["copy"] * 3:
        f = fns[role]
        t0 = time.perf_counter()
        for _ in range(iters):
            y = f(x, w)
        _sync(y)
        ms[role].append((time.perf_counter() - t0) / iters * 1e3)
    if min(ms["cand"]) > 200:
        print(json.dumps({**out, "ok": False, "kind": "runtime", "error": "launch too slow, probably recompiling"}))
        return
    print(json.dumps({**out, "correct": True, "timer": "torch", "cand_ms": float(np.median(ms["cand"])),
                      "bar_ms": float(np.median(ms["bar"])), "copy_ms": float(np.median(ms["copy"])),
                      "cand_rounds": ms["cand"], "bar_rounds": ms["bar"], "copy_rounds": ms["copy"], "info": info}))


def step_probe():
    out = {"python": sys.version.split()[0], "env": {k: os.environ.get(k) for k in
                                                       ("NEURON_RT_VISIBLE_CORES", "NEURON_LOGICAL_NC_CONFIG")}}
    for mod in ("nki", "nki.language", "nki.isa", "nrtpy", "torch", "torch_neuronx", "neuronxcc", "numpy", "boto3"):
        try:
            m = importlib.import_module(mod)
            out[mod] = getattr(m, "__version__", "ok")
        except Exception as e:  # noqa: BLE001
            out[mod] = f"IMPORT FAILED: {type(e).__name__}: {e}"[:200]
    try:
        importlib.import_module("neuronxcc.nki")
        out["neuronxcc.nki"] = "present"
    except Exception as e:  # noqa: BLE001
        out["neuronxcc.nki"] = f"absent ({type(e).__name__})"
    try:
        import nki
        out["nki_attrs"] = sorted(a for a in dir(nki) if not a.startswith("_"))
        import nrtpy
        out["nrtpy_attrs"] = sorted(a for a in dir(nrtpy) if not a.startswith("_"))
        out["NrtpyModel_attrs"] = sorted(a for a in dir(nrtpy.NrtpyModel) if not a.startswith("_"))
    except Exception as e:  # noqa: BLE001
        out["attrs_error"] = f"{type(e).__name__}: {e}"[:300]
    try:                                                   # the smoke kernel on the CPU simulator, no device
        import nki
        import numpy as np
        P = problem("rmsnorm")
        k = load_candidate(HERE / "smoke" / "good.py")
        inp = P.inputs((256, 512), 1)
        y = np.asarray(nki.simulate(k)(inp["x"], inp["w"]))
        ref = P.reference(inp["x"], inp["w"])
        out["simulate_good"] = {"max_abs_err": float(np.nanmax(np.abs(y - ref))),
                                "ok": bool(np.all(np.abs(y - ref) <= P.ATOL + P.RTOL * np.abs(ref)))}
    except Exception as e:  # noqa: BLE001
        out["simulate_good"] = f"{type(e).__name__}: {e}"[-600:]
    print(json.dumps(out))


# ------------------------------------------------------------------ the evaluation


def evaluate(cand: str, meta: dict) -> dict:
    prob = meta.get("problem", "rmsnorm")
    P = problem(prob)
    res = {"problem": prob, "steps": {}}
    tag = Path(cand).stem
    if timer() == "torch":
        res["timer"] = "torch"
        cache = OE_HOME / "bar" / "neff-cache"
        r = sub(["_torch_all", cand, prob, os.environ.get("OE_TIME_ROUNDS", "3")],
                {"TORCH_NEURONX_NEFF_CACHE_DIR": str(cache)}, timeout=900)
        res["steps"]["torch_all"] = {k: v for k, v in r.items() if k != "trace"}
        if not r.get("ok"):
            text = str(r.get("error", "")) + str(r.get("tail", ""))
            runtime = r.get("kind") in ("runtime", "refused") or r.get("crash") is not None or \
                any(m in text for m in RUNTIME_MARKERS)
            return {**res, "correct": False, "combined_score": 0.0, **({"evaluator_failed": 1.0} if runtime else {}),
                    "error": ("device/runtime failure: " if runtime else "compile or run failed: ") + text[-1200:]}
        if not r.get("correct"):
            return {**res, "correct": False, "combined_score": 0.0, "error": r.get("error", "wrong output")}
        return {**res, **_scored(P, r)}
    neff = None
    for (n, d), seed in P.CHECKS:
        art = fresh_dir("art", tag, f"{n}x{d}s{seed}")
        r = sub(["_shape", cand, prob, str(n), str(d), str(seed), str(art)], {"NKI_ARTIFACTS_DIR": str(art)})
        res["steps"][f"check_{n}x{d}_s{seed}"] = {k: v for k, v in r.items() if k != "trace"}
        if not r.get("ok"):
            text = str(r.get("error", "")) + str(r.get("tail", ""))
            # a guard refusal on the host means the Mac-side check was bypassed or out of step:
            # never archived as a score (evaluator_failed), as the box operator asked
            runtime = r.get("kind") in ("runtime", "refused") or r.get("crash") == "timeout" or \
                any(m in text for m in RUNTIME_MARKERS)
            return {**res, "correct": False, "combined_score": 0.0,
                    **({"evaluator_failed": 1.0} if runtime else {}),
                    "error": ("device/runtime failure: " if runtime else "compile or run failed: ") + text[-1200:]}
        if not r.get("correct"):
            return {**res, "correct": False, "combined_score": 0.0, "error": r.get("error", "wrong output")}
        if (n, d) == tuple(P.TIMING_SHAPE) and neff is None:
            neff = r.get("neff")
    n, d = P.TIMING_SHAPE
    res["timer"] = timer()
    if res["timer"] == "torch":
        cache = OE_HOME / "bar" / "neff-cache"
        t = sub(["_time_torch", cand, prob, str(n), str(d), "2"], {"TORCH_NEURONX_NEFF_CACHE_DIR": str(cache)},
                timeout=900)
        res["steps"]["time"] = t
        if not t.get("ok"):
            return {**res, "correct": True, "combined_score": 0.0, "evaluator_failed": 1.0,
                    "error": f"timing failed: {t.get('error') or t.get('tail')}"[:1500]}
        return {**res, **_scored(P, t)}
    if not neff:
        return {**res, "correct": True, "combined_score": 0.0, "evaluator_failed": 1.0,
                "error": "no NEFF found in NKI_ARTIFACTS_DIR after the timing-shape compile"}
    bar_dir = OE_HOME / "bar" / f"{prob}_{n}x{d}"
    bar_file = bar_dir / "bar.json"
    bar = json.loads(bar_file.read_text()) if bar_file.exists() else None
    if not bar or not bar.get("neff") or not Path(bar["neff"]).exists():
        bar_dir.mkdir(parents=True, exist_ok=True)
        cache = bar_dir / "neff-cache"
        bar = sub(["_bar", prob, str(n), str(d), str(cache)], {"TORCH_NEURONX_NEFF_CACHE_DIR": str(cache)}, timeout=900)
        if bar.get("ok") and bar.get("neff"):
            bar_file.write_text(json.dumps(bar))
    copy_file = bar_dir / "copy.json"
    copy = json.loads(copy_file.read_text()) if copy_file.exists() else None
    if not copy or not copy.get("neff") or not Path(copy["neff"]).exists():
        art = fresh_dir("art", "_copy")
        copy = sub(["_shape", str(HERE / "problems" / "copy_kernel.py"), prob, str(n), str(d), "1", str(art), "copy"],
                   {"NKI_ARTIFACTS_DIR": str(art)})
        if copy.get("ok") and copy.get("neff"):
            keep = bar_dir / "copy.neff"
            import shutil
            shutil.copy(copy["neff"], keep)
            copy["neff"] = str(keep)
            copy_file.write_text(json.dumps(copy))
    res["steps"]["bar"] = {k: v for k, v in bar.items() if k != "trace"}
    res["steps"]["copy"] = {k: v for k, v in (copy or {}).items() if k != "trace"}
    if not bar.get("ok") or not bar.get("neff"):
        return {**res, "correct": True, "combined_score": 0.0, "evaluator_failed": 1.0,
                "error": f"bar unavailable: {bar.get('error') or bar.get('tail') or 'no NEFF in the cache'}"[:1500]}
    roles = {"cand": neff, "bar": bar.get("neffs_all") or [bar["neff"]]}
    if copy and copy.get("ok") and copy.get("neff"):
        roles["copy"] = copy["neff"]
    t = sub(["_time", json.dumps(roles), prob, str(n), str(d), "2"])
    res["steps"]["time"] = t
    if not t.get("ok"):
        return {**res, "correct": True, "combined_score": 0.0, "evaluator_failed": 1.0,
                "error": f"timing failed: {t.get('error') or t.get('tail')}"[:1500]}
    return {**res, **_scored(P, t)}


def _scored(P, t):
    gbps = P.bytes_moved(P.TIMING_SHAPE) / (t["cand_ms"] * 1e-3) / 1e9
    extra = {"copy_ms": t["copy_ms"], "roofline_fraction": t["copy_ms"] / t["cand_ms"],
             "bar_roofline_fraction": t["copy_ms"] / t["bar_ms"]} if t.get("copy_ms") else {}
    return {"correct": True, "combined_score": t["bar_ms"] / t["cand_ms"], "candidate_ms": t["cand_ms"],
            "bar_ms": t["bar_ms"], "candidate_GBps": gbps, **extra}


def main():
    a = sys.argv[1:]
    if a and a[0] == "_shape":
        return step_shape(*a[1:])
    if a and a[0] == "_bar":
        return step_bar(*a[1:])
    if a and a[0] == "_time":
        return step_time(*a[1:])
    if a and a[0] == "_torch_all":
        return step_torch_all(*a[1:])
    if a and a[0] == "_time_torch":
        return step_time_torch(*a[1:])
    if a and a[0] == "_probe":
        return step_probe()
    cand, meta, out = a[0], json.loads(a[1]), a[2]
    t0 = time.time()
    try:
        res = evaluate(cand, meta)
    except Exception as e:  # noqa: BLE001 - a bug here is the evaluator's, not the candidate's
        res = {"correct": False, "combined_score": 0.0, "evaluator_failed": 1.0,
               "error": f"worker error: {type(e).__name__}: {e}"[-1500:], "trace": traceback.format_exc()[-2000:]}
    res["eval_s"] = round(time.time() - t0, 1)
    Path(out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
