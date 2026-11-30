# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""examples/nki: the S3-queue round trip, the runner's caps and house rules, the static check.
No trn2 and no AWS: a local directory stands in for the bucket and a fake worker for the device."""
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

_sleep = time.sleep          # conftest makes time.sleep a no-op for the provider; these tests need real waits
ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples" / "nki"
FAKE = Path(__file__).resolve().parent / "nki_fakes" / "fake_worker.py"

GOOD = '''import nki
import nki.language as nl

@nki.jit
def kernel(x, w):
    return x
'''


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def env(tmp_path, monkeypatch):
    q, home = tmp_path / "queue", tmp_path / "home"
    q.mkdir()
    home.mkdir()
    e = {"OE_ROOT": str(q), "OE_NKI_ROOT": str(q), "OE_HOME": str(home / "agent-oe"), "OE_LOCK_HOME": str(home),
         "OE_NO_LOCK": "1", "OE_WORKER": str(FAKE), "OE_POLL_S": "0.2", "OE_NKI_POLL_S": "0.2",
         "OE_HARD_STOP": "2099-01-01T00:00Z"}
    for k, v in e.items():
        monkeypatch.setenv(k, v)
    return e, q, home


def _serve(e, until_s=600, extra=()):
    until = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(time.time() + until_s))
    return subprocess.Popen([sys.executable, str(EX / "runner" / "oe_runner.py"), "serve", "--core", "0",
                             "--until", until, *extra], env={**os.environ, **e},
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def test_round_trip_through_the_queue(env, tmp_path):
    e, q, home = env
    ev = _load("nki_evaluator", EX / "evaluator.py")
    srv = _serve(e)
    try:
        good, wrong = tmp_path / "good.py", tmp_path / "wrong.py"
        good.write_text(GOOD)
        wrong.write_text(GOOD + "# WRONG\n")
        m = ev.evaluate(str(good))
        assert m["combined_score"] == 2.5 and m["candidate_us"] == 4.0
        w = ev.evaluate(str(wrong))
        assert w["combined_score"] == 0.0 and "abs error" in w["error"] and "evaluator_failed" not in w
    finally:
        (home / "agent-oe" / "STOP").parent.mkdir(parents=True, exist_ok=True)
        (home / "agent-oe" / "STOP").write_text("")
        srv.wait(timeout=30)
    outs = sorted(p.name for p in (q / "out").rglob("*"))
    assert sum(n.endswith(".done") for n in outs) == 2


def test_a_dead_worker_or_hang_is_an_evaluator_failure_not_a_score(env, tmp_path, monkeypatch):
    e, q, home = env
    monkeypatch.setenv("OE_CAND_CAP_S", "2")
    r = _load("oe_runner_t", EX / "runner" / "oe_runner.py")
    for marker in ("CRASH", "HANG"):
        c = tmp_path / f"{marker}.py"
        c.write_text(GOOD + f"# {marker}\n")
        t = time.time()
        res = r.run_candidate(0, c, {}, tmp_path / f"{marker}.out.json", 2)
        assert res is not None
        assert res["evaluator_failed"] == 1.0 and res["combined_score"] == 0.0
        assert time.time() - t < 20                      # the hang was killed at the cap


def test_runner_waits_while_another_lane_wants_the_chip(env, tmp_path):
    e, q, home = env
    (home / "chip.want_x").write_text("")
    (q / "in" / "g").mkdir(parents=True)
    (q / "in" / "g" / "c.py").write_text(GOOD)
    srv = _serve(e)
    _sleep(2)
    assert srv.poll() is None, srv.communicate()[0][-1500:]
    assert not (q / "out" / "g" / "c.done").exists()     # nothing started
    (home / "chip.want_x").unlink()
    for _ in range(100):
        if (q / "out" / "g" / "c.done").exists():
            break
        _sleep(0.2)
    (home / "agent-oe" / "STOP").write_text("")
    srv.wait(timeout=30)
    assert (q / "out" / "g" / "c.done").exists()


def test_device_command_takes_the_shared_locks_and_pins_cpus(monkeypatch, tmp_path):
    monkeypatch.delenv("OE_NO_LOCK", raising=False)
    monkeypatch.setenv("OE_LOCK_HOME", "/home/ubuntu")
    monkeypatch.setenv("OE_HOME", str(tmp_path / "agent-oe"))
    r = _load("oe_runner_l", EX / "runner" / "oe_runner.py")
    cmd = r.device_cmd(1, ["python", "w.py"])
    assert cmd[:4] == ["flock", "-s", "-o", "/home/ubuntu/chip.lock"]
    assert cmd[4:7] == ["flock", "-o", "/home/ubuntu/core1.lock"] and cmd[7:10] == ["taskset", "-c", "3,9"]
    assert r.device_cmd(0, ["x"], exclusive_chip=True)[1] == "-x"
    assert r.device_env(1)["NEURON_RT_VISIBLE_CORES"] == "1"


def test_serve_stops_before_the_hard_stop(env, monkeypatch):
    monkeypatch.setenv("OE_HARD_STOP", "2026-12-01T09:55Z")
    r = _load("oe_runner_d", EX / "runner" / "oe_runner.py")
    assert r._deadline("2026-12-02T00:00Z") == r.utc("2026-12-01T09:55Z") - 120
    assert r._deadline("2026-11-30T22:00Z") == r.utc("2026-11-30T22:00Z")


@pytest.mark.parametrize("body, why", [
    ("import os\n@nki.jit\ndef kernel(x):\n    return x\n", "import of 'os'"),
    ("import torch\n@nki.jit\ndef kernel(x):\n    return x\n", "import of 'torch'"),
    ("import nki\ndef kernel(x):\n    return x\n", "no @nki.jit"),
    ("import nki\n@nki.jit\ndef kernel(x):\n    return eval('x')\n", "'eval'"),
    ("import nki\n@nki.jit\ndef kernel(x):\n    return x.__class__\n", "beginning with _"),
    ("import numpy\nimport nki\n@nki.jit\ndef kernel(x):\n    return x\n", "import of 'numpy'"),
    ("import typing\nimport nki\n@nki.jit\ndef kernel(x):\n    return x\n", "import of 'typing'"),
    ("from math import *\nimport nki\n@nki.jit\ndef kernel(x):\n    return x\n", "import *"),
    ("import nki\nimport nki.language as nl\n@nki.jit\ndef kernel(x):\n    return nl.shared_constant('/etc/passwd')\n",
     "shared_constant"),
    ("import nki\n@nki.jit\ndef kernel(x):\n    return nki.compiler\n", "nki.compiler"),
    ("import nki\nclass A:\n    pass\n@nki.jit\ndef kernel(x):\n    return x\n", "top-level ClassDef"),
    ("import nki\nimport functools\n@functools.cache\n@nki.jit\ndef kernel(x):\n    return x\n", "import of 'functools'"),
    ("import nki\nprint(1)\n@nki.jit\ndef kernel(x):\n    return x\n", "top-level Expr"),
    ("import nki\n@nki.jit\ndef kernel(x):\n    t = 'a__b'\n    return x\n", "'__'"),
    ("import nki\nimport nki.language as nl\n@nki.jit\ndef kernel(x):\n    t = nl.bfloat16\n    return x\n",
     "lower-precision"),
])
def test_static_check_rejects(body, why):
    ev = _load("nki_evaluator_s", EX / "evaluator.py")
    assert why in ev.check_source(body)


def test_static_check_accepts_the_initial_program_and_the_smoke_kernels():
    ev = _load("nki_evaluator_a", EX / "evaluator.py")
    for f in [EX / "initial_program.py", EX / "runner" / "smoke" / "good.py", EX / "runner" / "smoke" / "bad.py",
              EX / "runner" / "problems" / "copy_kernel.py"]:
        assert ev.check_source(f.read_text()) is None, f


def test_the_worker_classifies_a_missing_runtime_as_an_evaluator_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("OE_HOME", str(tmp_path))
    monkeypatch.setenv("OE_TIMER", "nrtpy")
    w = _load("eval_worker_t", EX / "runner" / "eval_worker.py")
    monkeypatch.setattr(w, "sub", lambda *a, **k: {"ok": False, "kind": "runtime", "compiled": True,
                                                   "error": "ImportError: nki.runtime is not available"})
    r = w.evaluate(str(EX / "initial_program.py"), {"problem": "rmsnorm"})
    assert r["evaluator_failed"] == 1.0 and r["combined_score"] == 0.0
    monkeypatch.setattr(w, "sub", lambda *a, **k: {"ok": False, "kind": "compile", "compiled": False,
                                                   "error": "NCCError: partition dimension 256 exceeds maximum 128"})
    r = w.evaluate(str(EX / "initial_program.py"), {"problem": "rmsnorm"})
    assert "evaluator_failed" not in r and r["combined_score"] == 0.0 and "256" in r["error"]


def test_the_worker_scores_bar_over_candidate_and_reports_the_roofline(tmp_path, monkeypatch):
    monkeypatch.setenv("OE_HOME", str(tmp_path))
    monkeypatch.setenv("OE_TIMER", "nrtpy")
    w = _load("eval_worker_s", EX / "runner" / "eval_worker.py")
    neff = tmp_path / "k.neff"
    neff.write_text("x")

    def fake(args, env=None, timeout=0):
        if args[0] == "_shape":
            return {"ok": True, "correct": True, "neff": str(neff)}
        if args[0] == "_bar":
            return {"ok": True, "correct": True, "neff": str(neff), "neffs_all": [str(neff)]}
        return {"ok": True, "cand_ms": 0.5, "bar_ms": 1.0, "copy_ms": 0.4}
    monkeypatch.setattr(w, "sub", fake)
    r = w.evaluate(str(EX / "initial_program.py"), {"problem": "rmsnorm"})
    assert r["combined_score"] == 2.0 and r["roofline_fraction"] == pytest.approx(0.8)
    assert r["bar_roofline_fraction"] == pytest.approx(0.4)


def test_tarball_has_the_runner_files(tmp_path):
    import tarfile
    mt = _load("make_tarball", EX / "make_tarball.py")
    out = mt.build(tmp_path, with_nrtpy=False)          # no network in tests
    names = tarfile.open(out).getnames()
    for f in ("oe-runner/oe_runner.py", "oe-runner/eval_worker.py", "oe-runner/problems/rmsnorm.py",
              "oe-runner/problems/copy_kernel.py", "oe-runner/smoke/good.py", "oe-runner/smoke/bad.py",
              "oe-runner/guard.py"):
        assert f in names, f
    assert not any("__pycache__" in n for n in names)


def test_a_wait_for_the_chip_gives_up_at_the_deadline(env, tmp_path):
    e, q, home = env
    (home / "chip.want_x").write_text("")
    r = _load("oe_runner_w", EX / "runner" / "oe_runner.py")
    t = time.time()
    assert r.run_candidate(0, tmp_path / "c.py", {}, tmp_path / "o.json", 60, deadline=time.time() + 1) is None
    assert time.time() - t < 10


def test_the_timer_is_chosen_once_and_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("OE_HOME", str(tmp_path))
    monkeypatch.delenv("OE_TIMER", raising=False)
    w = _load("eval_worker_timer", EX / "runner" / "eval_worker.py")
    (tmp_path / "timer.json").write_text(json.dumps({"timer": "torch"}))
    assert w.timer() == "torch"
    monkeypatch.setenv("OE_TIMER", "nrtpy")
    assert w.timer() == "nrtpy"


def test_a_host_guard_refusal_is_an_evaluator_failure_not_a_score(tmp_path, monkeypatch):
    monkeypatch.setenv("OE_HOME", str(tmp_path))
    monkeypatch.setenv("OE_TIMER", "nrtpy")
    w = _load("eval_worker_ref", EX / "runner" / "eval_worker.py")
    monkeypatch.setattr(w, "sub", lambda *a, **k: {"ok": False, "kind": "refused", "error": "refused by the host guard"})
    r = w.evaluate(str(EX / "initial_program.py"), {"problem": "rmsnorm"})
    assert r["evaluator_failed"] == 1.0 and "guard" in r["error"]


def test_the_worker_environment_carries_no_aws_credentials(env, monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    monkeypatch.setenv("AWS_PROFILE", "aws")
    r = _load("oe_runner_env", EX / "runner" / "oe_runner.py")
    e = r.device_env(0)
    assert not any(k.startswith("AWS_") for k in e)


def test_the_torch_route_is_one_process_and_scores_bar_over_candidate(tmp_path, monkeypatch):
    monkeypatch.setenv("OE_HOME", str(tmp_path))
    monkeypatch.setenv("OE_TIMER", "torch")
    w = _load("eval_worker_torch", EX / "runner" / "eval_worker.py")
    calls = []

    def fake(args, env=None, timeout=0):
        calls.append(args[0])
        return {"ok": True, "correct": True, "cand_ms": 0.47, "bar_ms": 1.35, "copy_ms": 0.42}
    monkeypatch.setattr(w, "sub", fake)
    r = w.evaluate(str(EX / "initial_program.py"), {"problem": "rmsnorm"})
    assert calls == ["_torch_all"] and r["combined_score"] == pytest.approx(1.35 / 0.47)
    assert r["roofline_fraction"] == pytest.approx(0.42 / 0.47) and r["timer"] == "torch"
    monkeypatch.setattr(w, "sub", lambda *a, **k: {"ok": True, "correct": False, "error": "wrong output at shape"})
    assert w.evaluate(str(EX / "initial_program.py"), {})["combined_score"] == 0.0
    monkeypatch.setattr(w, "sub", lambda *a, **k: {"ok": False, "crash": 1, "tail": "Segmentation fault"})
    assert w.evaluate(str(EX / "initial_program.py"), {})["evaluator_failed"] == 1.0


def test_no_aws_neuron_binaries_are_committed():
    import subprocess as sp
    tracked = sp.run(["git", "ls-files", "examples/nki"], capture_output=True, text=True, cwd=ROOT).stdout
    assert ".whl" not in tracked, "AWS Neuron wheels are licensed non-transferable; fetch them at build time"
