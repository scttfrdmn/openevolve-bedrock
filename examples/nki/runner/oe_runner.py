# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""
Box-side runner for NKI candidates on a shared trn2 (issue #34).

The Mac side (``examples/nki/evaluator.py``) puts each candidate at ``<root>/in/<gen>/<cand>.py``.
This runner, on the trn2 host, evaluates each one on one NeuronCore and writes
``<root>/out/<gen>/<cand>.json`` and then ``<cand>.done``. ``<root>`` is an S3 prefix
(``s3://bucket/oe``) or, for tests, a local directory.

    python oe_runner.py setup
    python oe_runner.py probe                      # host-only: imports, nrtpy API, simulator
    python oe_runner.py smoke --core K
    python oe_runner.py serve --core K --until 2026-11-30T22:00Z [--exclusive-chip]
    python oe_runner.py pack

House rules of the shared box, enforced here rather than left to the operator:
- everything under ``$OE_HOME`` (default ``/home/ubuntu/agent-oe``): private venv layered on the
  read-only DLAMI venv with a ``.pth``, TMPDIR, NEFF cache, logs;
- every device run goes through ``flock -s -o ~/chip.lock flock -o ~/core<k>.lock taskset -c
  <k+2>,<k+8>``, with ``NEURON_RT_VISIBLE_CORES=<k>``. ``--exclusive-chip`` takes the chip lock
  exclusively, for a whole-chip slice only;
- nothing starts while ``~/chip.want_x`` exists;
- one device process at a time (hence at most one compile); a hard cap per candidate
  (default 19 min); serve stops at ``--until`` or at the box's hard stop, whichever is first;
- children are killed by their own process group, never by name.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OE_HOME = Path(os.environ.get("OE_HOME", "/home/ubuntu/agent-oe"))
ROOT = os.environ.get("OE_ROOT", "s3://trnsci-window-apse4-ff461a53/oe")
REGION = os.environ.get("OE_REGION", "ap-southeast-4")
DLAMI_VENV = Path(os.environ.get("OE_DLAMI_VENV", "/opt/aws_neuronx_venv_torch_neuronx_2_14_0"))
HARD_STOP = os.environ.get("OE_HARD_STOP", "2026-12-01T09:55Z")
CAND_CAP_S = int(os.environ.get("OE_CAND_CAP_S", 19 * 60))
POLL_S = float(os.environ.get("OE_POLL_S", "5"))
HOME = Path(os.environ.get("OE_LOCK_HOME", str(Path.home())))
NO_LOCK = os.environ.get("OE_NO_LOCK") == "1"        # tests only: no flock/taskset on macOS


def log(*a):
    line = f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} " + " ".join(map(str, a))
    print(line, flush=True)
    try:
        (OE_HOME / "logs").mkdir(parents=True, exist_ok=True)
        with open(OE_HOME / "logs" / "runner.log", "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


def utc(s: str) -> float:
    return dt.datetime.strptime(s.replace("Z", "+0000"), "%Y-%m-%dT%H:%M%z").timestamp()


# ---------------------------------------------------------------- storage


class Store:
    """``in/``, ``out/`` and ``pack/`` under an S3 prefix or a local directory."""

    def __init__(self, root: str):
        self.root = root.rstrip("/")
        self.s3 = self.root.startswith("s3://")
        if self.s3:
            bucket, _, prefix = self.root[5:].partition("/")
            self.bucket, self.prefix = bucket, prefix
            try:
                import boto3
                self.client = boto3.client("s3", region_name=REGION)
            except ImportError:
                self.client = None          # fall back to the aws CLI

    def _key(self, rel):
        return f"{self.prefix}/{rel}" if self.prefix else rel

    def list(self, rel: str):
        """Relative names under ``rel`` (recursive)."""
        if not self.s3:
            base = Path(self.root) / rel
            return sorted(str(p.relative_to(Path(self.root))) for p in base.rglob("*") if p.is_file()) \
                if base.exists() else []
        out = []
        if self.client:
            pag = self.client.get_paginator("list_objects_v2")
            for page in pag.paginate(Bucket=self.bucket, Prefix=self._key(rel)):
                out += [o["Key"][len(self.prefix) + 1 if self.prefix else 0:] for o in page.get("Contents", [])]
        else:
            p = subprocess.run(["aws", "s3", "ls", "--recursive", "--region", REGION,
                                f"s3://{self.bucket}/{self._key(rel)}"], capture_output=True, text=True)
            for line in p.stdout.splitlines():
                key = line.split(maxsplit=3)[-1]
                out.append(key[len(self.prefix) + 1 if self.prefix else 0:])
        return sorted(out)

    def get(self, rel: str, dest: Path):
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not self.s3:
            shutil.copy(Path(self.root) / rel, dest)
        elif self.client:
            self.client.download_file(self.bucket, self._key(rel), str(dest))
        else:
            subprocess.run(["aws", "s3", "cp", "--quiet", "--region", REGION,
                            f"s3://{self.bucket}/{self._key(rel)}", str(dest)], check=True)

    def put_text(self, rel: str, text: str):
        if not self.s3:
            p = Path(self.root) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        elif self.client:
            self.client.put_object(Bucket=self.bucket, Key=self._key(rel), Body=text.encode())
        else:
            subprocess.run(["aws", "s3", "cp", "--quiet", "--region", REGION, "-",
                            f"s3://{self.bucket}/{self._key(rel)}"], input=text, text=True, check=True)

    def put_file(self, rel: str, src: Path):
        if not self.s3:
            p = Path(self.root) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, p)
        elif self.client:
            self.client.upload_file(str(src), self.bucket, self._key(rel))
        else:
            subprocess.run(["aws", "s3", "cp", "--quiet", "--region", REGION, str(src),
                            f"s3://{self.bucket}/{self._key(rel)}"], check=True)


# ---------------------------------------------------------------- device runs


def venv_python() -> str:
    if NO_LOCK:
        return sys.executable
    return str(OE_HOME / "venv" / "bin" / "python")


def device_cmd(core: int, argv: list, exclusive_chip: bool = False) -> list:
    if NO_LOCK:
        return argv
    chip = ["flock", "-x" if exclusive_chip else "-s", "-o", str(HOME / "chip.lock")]
    return chip + ["flock", "-o", str(HOME / f"core{core}.lock"),
                   "taskset", "-c", f"{core + 2},{core + 8}"] + argv


def device_env(core: int) -> dict:
    tmp = OE_HOME / "tmp"
    cache = OE_HOME / "neff-cache"
    tmp.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    if Path("/opt/aws/neuron/lib").is_dir() and "/opt/aws/neuron/lib" not in ld:   # nrtpy needs the runtime libs
        ld = "/opt/aws/neuron/lib" + (":" + ld if ld else "")
    path = os.environ.get("PATH", "")
    for b in (OE_HOME / "venv" / "bin", DLAMI_VENV / "bin"):    # nki runs neuronx-cc from PATH
        if str(b) not in path.split(":"):
            path = f"{b}:{path}"
    # the worker executes LLM-written code: no AWS credentials or config in its environment
    base = {k: v for k, v in os.environ.items() if not k.startswith(("AWS_", "BOTO"))}
    return {**base, "PATH": path, "LD_LIBRARY_PATH": ld, "NEURON_RT_VISIBLE_CORES": str(core),
            "TMPDIR": str(tmp),
            "NEURON_COMPILE_CACHE_URL": str(cache), "NEURON_CC_FLAGS": os.environ.get("NEURON_CC_FLAGS", ""),
            "OE_HOME": str(OE_HOME), "PYTHONDONTWRITEBYTECODE": "1"}


def wait_for_chip(deadline: float = float("inf")) -> bool:
    """Start nothing while another lane wants the chip exclusively. False if the deadline
    passes or a STOP file appears while waiting."""
    flag = HOME / "chip.want_x"
    if flag.exists():
        log("chip.want_x present: waiting")
        while flag.exists():
            if time.time() >= deadline or (OE_HOME / "STOP").exists():
                return False
            time.sleep(min(10, POLL_S * 2))
        log("chip.want_x cleared")
    return True


def run_candidate(core: int, cand: Path, meta: dict, out_json: Path, cap_s: float, exclusive_chip=False,
                  deadline: float = float("inf")) -> dict | None:
    """The candidate's result, or None if it never started (deadline or STOP while waiting)."""
    if not wait_for_chip(deadline):
        return None
    cap_s = min(cap_s, deadline - time.time() - 30) if deadline != float("inf") else cap_s
    worker = os.environ.get("OE_WORKER", str(HERE / "eval_worker.py"))     # tests swap in a fake
    argv = [venv_python(), worker, str(cand), json.dumps(meta), str(out_json)]
    t0 = time.time()
    proc = subprocess.Popen(device_cmd(core, argv, exclusive_chip), env=device_env(core),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        output, _ = proc.communicate(timeout=cap_s)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)       # our own process group, never by name
        output, _ = proc.communicate()
        return {"evaluator_failed": 1.0, "combined_score": 0.0, "error": f"candidate over the {cap_s:.0f} s cap",
                "wall_s": round(time.time() - t0, 1), "log_tail": (output or "")[-1500:]}
    if out_json.exists():
        try:
            res = json.loads(out_json.read_text())
            res["wall_s"] = round(time.time() - t0, 1)
            return res
        except ValueError:
            pass
    # no result file: the worker died (runtime, OOM, lock), not a verdict on the candidate (#47)
    return {"evaluator_failed": 1.0, "combined_score": 0.0, "error": f"worker exited {proc.returncode} without a result",
            "wall_s": round(time.time() - t0, 1), "log_tail": (output or "")[-1500:]}


# ---------------------------------------------------------------- commands


def cmd_setup(_):
    """Private venv on top of the read-only DLAMI venv; check the imports the worker needs."""
    venv = OE_HOME / "venv"
    if not venv.exists():          # the DLAMI venv's own interpreter, so its site-packages match
        subprocess.run([str(DLAMI_VENV / "bin" / "python"), "-m", "venv", "--without-pip", str(venv)], check=True)
    site = next((DLAMI_VENV / "lib").glob("python3*/site-packages"))
    mine = next((venv / "lib").glob("python3*/site-packages"))
    (mine / "oe_dlami.pth").write_text(f"import site; site.addsitedir({str(site)!r})\n")
    for d in ("tmp", "neff-cache", "logs", "work"):
        (OE_HOME / d).mkdir(parents=True, exist_ok=True)
    import zipfile                         # nrtpy (AWS's wheel, bundled): unpacked into the private venv only
    for whl in sorted((HERE / "wheels").glob("nrtpy-*cp312*.whl")):
        zipfile.ZipFile(whl).extractall(mine)
        log(f"setup: unpacked {whl.name} into the private venv")
    p = subprocess.run([str(venv / "bin" / "python"), "-c", "import nki, numpy; print('nki', nki.__name__)"],
                       capture_output=True, text=True, env=device_env(0))
    log("setup:", (p.stdout + p.stderr).strip()[-500:])
    return 0 if p.returncode == 0 else 1            # nrtpy, torch_neuronx, boto3: reported by `probe`


def _deadline(until: str) -> float:
    return min(utc(until), utc(HARD_STOP) - 120)


def cmd_serve(a):
    store = Store(ROOT)
    deadline = _deadline(a.until)
    done = set()
    log(f"serve core {a.core} until {dt.datetime.fromtimestamp(deadline, dt.timezone.utc):%H:%MZ}"
        f"{' (exclusive chip)' if a.exclusive_chip else ''}")
    n = 0
    while time.time() < deadline:
        if (OE_HOME / "STOP").exists():
            log("STOP file: exiting")
            break
        names = store.list("in/")
        outs = set(store.list("out/"))
        todo = [k for k in names if k.endswith(".py") and k not in done
                and k.replace("in/", "out/", 1)[:-3] + ".done" not in outs]
        if not todo:
            if a.once:
                break
            time.sleep(POLL_S)
            continue
        for key in todo:
            left = deadline - time.time()
            if left < 60 or (OE_HOME / "STOP").exists():
                break
            rel = key[len("in/"):-3]                       # <gen>/<cand>
            work = OE_HOME / "work" / rel
            cand = work.with_suffix(".py")
            store.get(key, cand)
            meta_key = key[:-3] + ".json"
            meta = {}
            if meta_key in names:
                store.get(meta_key, work.with_suffix(".meta.json"))
                meta = json.loads(work.with_suffix(".meta.json").read_text())
            res = run_candidate(a.core, cand, meta, work.with_suffix(".out.json"), min(CAND_CAP_S, left - 30),
                                a.exclusive_chip, deadline)
            if res is None:                              # not started: leave it queued, no marker
                break
            res["core"] = a.core
            work.with_suffix(".result.json").write_text(json.dumps(res))
            store.put_text(f"out/{rel}.json", json.dumps(res))
            store.put_text(f"out/{rel}.done", "")
            done.add(key)
            n += 1
            log(f"{rel}: score {res.get('combined_score')} {str(res.get('error', ''))[:80]} ({res.get('wall_s')} s)")
    log(f"serve done: {n} candidates")
    return 0


def cmd_smoke(a):
    """A known-good and a known-bad kernel through the full path. Tries nrtpy (device timing) first,
    then torch-neuronx launches, and keeps the first timer that passes in $OE_HOME/timer.json, so a
    run never mixes timers. Results to out/smoke/."""
    store = Store(ROOT)
    a.once, a.exclusive_chip = True, False
    timer_file = OE_HOME / "timer.json"
    OE_HOME.mkdir(parents=True, exist_ok=True)
    tried, good, bad, gen = {}, {}, {}, ""
    timers = [os.environ["OE_TIMER"]] if os.environ.get("OE_TIMER") in ("nrtpy", "torch") else ["nrtpy", "torch"]
    for t in timers:
        timer_file.write_text(json.dumps({"timer": t}))
        gen = f"smoke-{t}-{int(time.time())}"                # fresh each time: S3 keeps old markers
        for name in ("good", "bad"):
            store.put_file(f"in/{gen}/{name}.py", HERE / "smoke" / f"{name}.py")
            store.put_text(f"in/{gen}/{name}.json", json.dumps({"problem": "rmsnorm"}))
        a.until = dt.datetime.fromtimestamp(time.time() + 25 * 60, dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
        cmd_serve(a)

        def result(name):
            f = OE_HOME / "work" / gen / f"{name}.result.json"
            return json.loads(f.read_text()) if f.exists() else {}
        good, bad = result("good"), result("bad")
        tried[t] = {"good": good.get("combined_score"), "error": str(good.get("error", ""))[:300]}
        if good.get("correct") and good.get("combined_score", 0) > 0:
            break
    ok = bool(good.get("correct")) and good.get("combined_score", 0) > 0 and not bad.get("correct", True)
    chosen = json.loads(timer_file.read_text())["timer"] if ok else None
    if not ok:
        timer_file.unlink(missing_ok=True)
    log(f"smoke {'PASSED' if ok else 'FAILED'} (timer {chosen}); tried {json.dumps(tried)[:600]}")
    log(f"  good {good.get('combined_score')} {str(good.get('error', ''))[:120]} | bad correct={bad.get('correct')} "
        f"{str(bad.get('error', ''))[:120]}")
    store.put_text("out/smoke/summary.json", json.dumps({"passed": ok, "timer": chosen, "tried": tried, "gen": gen,
                                                         "good": good, "bad": bad}))
    return 0 if ok else 1


def cmd_probe(_):
    """Host-only, no device: versions, imports, the nrtpy API, and the smoke kernel on the NKI
    simulator. Safe to run outside a slot. Result to <root>/out/probe/<ts>.json."""
    env = {**device_env(0), "NEURON_LOGICAL_NC_CONFIG": "2"}       # LD_LIBRARY_PATH for nrtpy, no AWS_*
    env.pop("NEURON_RT_VISIBLE_CORES", None)                          # host-only: claims no core
    (OE_HOME / "tmp").mkdir(parents=True, exist_ok=True)
    p = subprocess.run([venv_python(), str(HERE / "eval_worker.py"), "_probe"], env=env, capture_output=True,
                       text=True, timeout=600)
    line = next((l for l in reversed(p.stdout.splitlines()) if l.startswith("{")), None)
    res = json.loads(line) if line else {"error": (p.stdout + p.stderr)[-3000:]}
    Store(ROOT).put_text(f"out/probe/{int(time.time())}.json", json.dumps(res, indent=1))
    log("probe:", json.dumps({k: res.get(k) for k in ("nki", "nrtpy", "torch_neuronx", "neuronxcc.nki",
                                                       "simulate_good")})[:800])
    return 0 if line else 1


def cmd_pack(_):
    """Logs and per-candidate results to <root>/pack/ (NEFFs and caches stay on the box)."""
    out = OE_HOME / f"pack-{int(time.time())}.tar.gz"
    with tarfile.open(out, "w:gz") as t:
        for d in ("logs", "work"):
            if (OE_HOME / d).exists():
                t.add(OE_HOME / d, arcname=d, filter=lambda ti: None if ti.name.endswith(".neff") else ti)
    Store(ROOT).put_file(f"pack/{out.name}", out)
    log(f"packed {out.name} ({out.stat().st_size} bytes)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="oe_runner")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    s = sub.add_parser("serve")
    s.add_argument("--core", type=int, required=True)
    s.add_argument("--until", required=True, help="UTC, e.g. 2026-11-30T22:00Z")
    s.add_argument("--exclusive-chip", action="store_true", help="only inside a granted whole-chip slice")
    s.add_argument("--once", action="store_true", help="exit when the queue is empty")
    k = sub.add_parser("smoke")
    k.add_argument("--core", type=int, required=True)
    sub.add_parser("pack")
    sub.add_parser("probe", help="host-only checks; no device, safe outside a slot")
    a = p.parse_args(argv)
    return {"setup": cmd_setup, "serve": cmd_serve, "smoke": cmd_smoke, "pack": cmd_pack,
            "probe": cmd_probe}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
