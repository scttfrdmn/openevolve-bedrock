# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""
Evaluator for evolving a C multigrid solver (issue #96, a phase-3 problem for #92 under #129).

The problem: -div(a grad u) = f on the unit cube with zero Dirichlet boundary, a 7-point operator
on a 3-D vertex grid of 255^3 interior points, face coefficients from a smooth random field a
(contrast 10) and a random right-hand side, both seeded per instance. A candidate is a C file
defining

    void solve(int n, const double *restrict ax, const double *restrict ay, const double *restrict az,
               const double *restrict f, double *restrict u)

which must leave ||f - A u||_2 <= 1e-8 ||f||_2 (the harness's own operator, in double). It may use
OpenMP and ``immintrin.h``. The score is relative to the initial program (textbook V(2,2) cycles
with weighted Jacobi, full weighting and trilinear interpolation), built with the same flags and
timed in the same process on the same instances:

    combined_score = median over rounds of bar_ms / candidate_ms

``harness/harness.c`` is the fixed main: the residual check on a seed, a stale-result check
(input A, then A with f changed in a block, then A with the coefficients changed there), the
inputs checked unchanged, guard zones around every array, u's boundary checked still 0 and its
interior NaN-filled before every call, and every timed call checked. Every timed call gets a
fresh instance, the same for the bar and the candidate.

A candidate scores 0 if the static guard here rejects it (headers outside a whitelist, inline
asm, process, file or timer APIs, token pasting, compiler-option pragmas), if its object file
defines a global symbol other than ``solve``, calls anything but the OpenMP runtime, memory and
math functions, or adds startup code (``harness/run.sh``), if it fails to compile, crashes,
times out, or fails any check. If the host, SSH or the container gives no answer, the result
carries ``evaluator_failed: 1.0`` so the integrity layer retries it (#47).

Evaluation runs on an x86_64 host over SSH, in a container (``gcc:14``) with no network, a
read-only root and source mount, 6 GB of memory, cores 0-15 (one hardware thread each),
``OMP_NUM_THREADS=16 OMP_PROC_BIND=close OMP_PLACES=cores``, ``-O3 -march=native -fopenmp``. A
lock on the host runs one evaluation at a time.

The bound (``measure_bound``, ``evaluate_bound``) runs in a second image built from ``gcc:14``
with hypre (``image/Dockerfile``; ``prepare-bound`` builds it on the host): the bar and a work unit
(one fine-grid residual) from the harness, then hypre's PFMG and SMG, alone and as PCG
preconditioners, on the same instances, cores and tolerance, each solution checked by the
harness's residual. U = bar_ms / (the fastest hypre configuration's ms). The loose ceiling, 10 work
units, is reported beside it as U_loose, not used as U.

Environment (all optional):

    MULTIGRID_HOST          ssh target (default janus.local)
    MULTIGRID_IMAGE         container image for evaluations (default gcc:14)
    MULTIGRID_BOUND_IMAGE   container image for the bound (default oeb-multigrid-hypre:3.2.1)
    MULTIGRID_CPUS          --cpuset-cpus (default 0-15: one hardware thread per core on janus)
    MULTIGRID_REMOTE_DIR    work directory under ~ on the host (default oeb-multigrid)
    MULTIGRID_RUN_TIMEOUT   seconds for the harness run inside the container (default 180)
    MULTIGRID_MAX_OTHER_CPUS  mean CPUs other processes may use during the timed rounds (default 0.5);
                          above it the result is an evaluator failure, retried, not a score
    MULTIGRID_LOCK_WAIT     seconds to wait for another evaluation on the host (default 600), so the
                          worst case (~1080 s, with the run timeout) ends inside the configs'
                          1200 s evaluator timeout and a wait is retried, not scored 0
    MULTIGRID_HYPRE_CONFIGS hypre configurations the bound times (default: the shortlist below;
                          "sweep" for all of them, see harness/hypre_bound.c)
    MULTIGRID_HYPRE_BUILDS  hypre builds the bound times (default: omp src-mpi debian-mpi)

    python examples/multigrid/evaluator.py prepare           # the gcc:14 image on the host
    python examples/multigrid/evaluator.py prepare-bound     # build the hypre image on the host
    python examples/multigrid/evaluator.py bound             # bar, work unit, hypre, U (JSON)
    python examples/multigrid/evaluator.py headroom [RUNS]   # RUNS bound runs, one CSV row
    python examples/multigrid/evaluator.py score PROGRAM.c [HELDOUT_SEED]
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shlex
import socket
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "harness"
INITIAL = HERE / "initial_program.c"
IMAGE_DIR = HERE / "image"
HARNESS_FILES = ("harness.c", "problem.c", "problem.h", "proto.h", "run.sh", "hypre_bound.c", "hypre_bound.sh")
HYPRE_VERSION = "3.2.1"
HYPRE_URL = f"https://github.com/hypre-space/hypre/archive/refs/tags/v{HYPRE_VERSION}.tar.gz"
HYPRE_SHA256 = "3083cf943e1dab54517acae36afad72a4ada2c72c9567e525fc9c6efedb14e0c"
# The five fastest configurations of the full sweep on janus (README), re-timed by every bound
# run on every build. SOLVER:relax:rap:skip:pre:post, as in harness/hypre_bound.c.
HYPRE_SHORTLIST = "pcg-pfmg:2:1:1:1:1 pcg-pfmg:2:1:1:2:2 pfmg:3:1:1:1:1 pfmg:3:1:1:2:2 pcg-pfmg:1:1:1:2:2"

INCLUDES = {"omp.h", "immintrin.h", "stdlib.h", "string.h", "math.h", "stdint.h", "stddef.h", "stdbool.h"}
DIRECTIVES = {"", "include", "pragma", "define", "undef", "if", "ifdef", "ifndef", "elif", "else", "endif",
              "error", "warning"}
PRAGMA_OK = re.compile(r"\s*(omp\b.*|GCC\s+(ivdep|unroll\s+\d+|diagnostic\b.*))\s*$")
# What the object-file checks in run.sh can't see (inline asm, pragmas and attributes that change
# compilation, token pasting that hides a name), plus process, file and timer APIs for an early,
# clear reason; run.sh's symbol whitelist is the backstop for any other call.
BANNED_NAMES = re.compile(
    r"\b(asm|__asm|__asm__|_Pragma|syscall|system|popen|fork|vfork|clone|exec[lv]\w*|fexecve|fopen|freopen|"
    r"mmap|mprotect|dlopen|dlsym|pthread_\w+|signal|sigaction|setjmp|longjmp|getenv|atexit|main|"
    r"clock_gettime|gettimeofday|omp_get_wtime|omp_get_wtick|"
    r"constructor|destructor|__constructor__|__destructor__|optimize|__optimize__|"
    r"__builtin_(frame_address|return_address|extract_return_addr|apply\w*|setjmp|longjmp|eh_return\w*))\b")
TIMER = re.compile(r"rdtsc|rdpmc", re.IGNORECASE)
DEFINES_SOLVE = re.compile(r"\bvoid\s+solve\s*\(")
LANG_TAG = re.compile(r"\A\s*(?:c|C|cpp|c\+\+|h)[ \t]*\n")   # parse_full_rewrite's fallback keeps ```cpp's tag


def host() -> str:
    return os.environ.get("MULTIGRID_HOST", "janus.local")


def image() -> str:
    return os.environ.get("MULTIGRID_IMAGE", "gcc:14")


def bound_image() -> str:
    return os.environ.get("MULTIGRID_BOUND_IMAGE", f"oeb-multigrid-hypre:{HYPRE_VERSION}")


def _strip_comments(code: str) -> str | None:
    """Comments to a space, as the compiler sees them; string and char literals kept. None if a
    comment is unterminated."""
    out, i, n = [], 0, len(code)
    while i < n:
        if code.startswith("//", i):
            j = code.find("\n", i)
            i = n if j < 0 else j
            out.append(" ")
        elif code.startswith("/*", i):
            j = code.find("*/", i + 2)
            if j < 0:
                return None
            i = j + 2
            out.append(" ")
        elif code[i] in "\"'":
            q, j = code[i], i + 1
            while j < n and code[j] != q and code[j] != "\n":
                j += 2 if code[j] == "\\" else 1
            out.append(code[i:j + 1])
            i = j + 1
        else:
            out.append(code[i])
            i += 1
    return "".join(out)


def check_source(code: str) -> str | None:
    """Reason the candidate is rejected before it is built, or None."""
    text = _strip_comments(code.replace("\\\r\n", "").replace("\\\n", ""))   # line splices first, as cpp does
    if text is None:
        return "unterminated comment"
    if "##" in text or "%:" in text:
        return "token pasting (##) and the %: digraph are not allowed"
    for line in text.splitlines():
        m = re.match(r"\s*#\s*(\w*)(.*)", line)
        if not m:
            continue
        d, rest = m.groups()
        if d not in DIRECTIVES:
            return f"preprocessor directive #{d} is not allowed"
        if d == "include":
            inc = re.fullmatch(r"\s*<([\w./]+)>\s*", rest)
            if not inc or inc.group(1) not in INCLUDES:
                return (f"#include{rest} is not allowed; the allowed headers are "
                        + ", ".join(f"<{h}>" for h in sorted(INCLUDES)))
        if d == "pragma" and not PRAGMA_OK.match(rest):
            return f"#pragma{rest} is not allowed (only omp, GCC ivdep, GCC unroll N)"
    bare = re.sub(r"'(?:\\.|[^'\\\n])*'", "' '", re.sub(r'"(?:\\.|[^"\\\n])*"', '""', text))
    m = BANNED_NAMES.search(bare) or TIMER.search(bare)
    if m:
        return (f"{m.group(0)!r} is not allowed: no inline asm, process, file, signal or timer APIs, "
                "no constructors or optimize attributes")
    if not DEFINES_SOLVE.search(bare):
        return ("the program must define void solve(int n, const double *ax, const double *ay, const double *az, "
                "const double *f, double *u)")
    return None


def bar_source() -> str:
    """The bar: the initial program with solve renamed bar_solve (its helpers are static)."""
    src, k = DEFINES_SOLVE.subn("void bar_solve(", INITIAL.read_text())
    assert k == 1, "initial_program.c must define solve exactly once"
    return src


def _bundle(candidate: str) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        files = {"candidate.c": candidate, "bar.c": bar_source(),
                 **{f: (HARNESS / f).read_text() for f in HARNESS_FILES}}
        for name, text in files.items():
            data = text.encode()
            ti = tarfile.TarInfo(name)
            ti.size, ti.mode, ti.mtime = len(data), 0o644, int(time.time())
            t.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def _hypre_timeout() -> int:
    return int(os.environ.get("MULTIGRID_HYPRE_TIMEOUT", 1500))


def _remote_command(mode: str, seed: int) -> str:
    root = shlex.quote(os.environ.get("MULTIGRID_REMOTE_DIR", "oeb-multigrid"))
    run_t = int(os.environ.get("MULTIGRID_RUN_TIMEOUT", 180))
    wait = int(os.environ.get("MULTIGRID_LOCK_WAIT", 600))
    bound = mode == "bound"
    # The bound runs hypre after the harness: more memory, shared memory for MPI, its own timeout
    # per build (three builds), and the configurations to time.
    extra = (f"--shm-size 2g -e MULTIGRID_HYPRE_TIMEOUT={_hypre_timeout()} "
             f"-e MULTIGRID_HYPRE_CONFIGS={shlex.quote(os.environ.get('MULTIGRID_HYPRE_CONFIGS', HYPRE_SHORTLIST))} "
             f"-e MULTIGRID_HYPRE_BUILDS={shlex.quote(os.environ.get('MULTIGRID_HYPRE_BUILDS', 'omp src-mpi debian-mpi'))} "
             f"-e MULTIGRID_HYPRE_ROUNDS={int(os.environ.get('MULTIGRID_HYPRE_ROUNDS', 5))} "
             if bound else "")
    outer = run_t + 240 + (3 * _hypre_timeout() if bound else 0)
    docker = (f"docker run --rm --name \"$name\" --pull never --network none --read-only "
              f"--tmpfs /tmp:rw,exec,size=1g --memory {'16g' if bound else '6g'} "
              f"--memory-swap {'16g' if bound else '6g'} --pids-limit 512 --ulimit core=0 "
              f"--cpuset-cpus {shlex.quote(os.environ.get('MULTIGRID_CPUS', '0-15'))} "
              f"--cap-drop ALL --security-opt no-new-privileges -u \"$(id -u):$(id -g)\" "
              f"-e OMP_NUM_THREADS=16 -e OMP_PROC_BIND=close -e OMP_PLACES=cores -e MULTIGRID_RUN_TIMEOUT={run_t} "
              f"{extra}-v \"$d\":/w:ro {shlex.quote(bound_image() if bound else image())} sh /w/run.sh {mode} {int(seed)}")
    return (f"set -u; root=~/{root}; mkdir -p \"$root\" && d=$(mktemp -d \"$root/e.XXXXXX\") || exit 3; "
            f"trap 'rm -rf \"$d\"' EXIT; tar -x -C \"$d\" && chmod -R a+rX \"$d\" || exit 3; "
            f"name=oeb-multigrid-${{d##*.}}; "
            f"flock -w {wait} \"$root/lock\" timeout -k 10 {outer} {docker}; rc=$?; "
            f"docker rm -f \"$name\" >/dev/null 2>&1; echo \"OEB_DOCKER_RC $rc\"")


def _ssh(code: str, mode: str, seed: int) -> tuple[str, str, int] | dict:
    budget = (int(os.environ.get("MULTIGRID_LOCK_WAIT", 600)) + int(os.environ.get("MULTIGRID_RUN_TIMEOUT", 180))
              + 300 + (3 * _hypre_timeout() if mode == "bound" else 0))
    try:
        p = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host(),
                            _remote_command(mode, seed)], input=_bundle(code), capture_output=True, timeout=budget)
    except subprocess.TimeoutExpired:
        return {"evaluator_failed": True, "error": f"no answer from {host()} within {budget} s"}
    return p.stdout.decode(errors="replace"), p.stderr.decode(errors="replace"), p.returncode


def run_remote(code: str, mode: str = "eval", seed: int = 0) -> dict:
    """The harness's JSON, or {"correct": False, "error"} for the candidate's failure, or
    {"evaluator_failed": True, "error"} when the host, SSH or the container gave no answer."""
    r = _ssh(code, mode, seed)
    if isinstance(r, dict):
        return r
    out, err, rc = r
    lines = out.splitlines()
    for i, l in enumerate(lines):     # run.sh prints either this (then a log tail) or the harness's JSON
        if l.startswith("OEB_FAIL "):
            detail = "\n".join(x for x in lines[i + 1:] if not x.startswith("OEB_DOCKER_RC"))
            return {"correct": False, "error": (l[len("OEB_FAIL "):] + ("\n" + detail if detail else ""))[:1500]}
    js = next((l for l in reversed(lines) if l.startswith("{") and '"hypre"' not in l), None)
    if js is not None:
        try:
            res = json.loads(js)
            if mode == "bound":
                res["hypre"] = [json.loads(l) for l in lines if l.startswith('{"hypre"')]
            return res
        except json.JSONDecodeError:
            pass
    tail = (out + err).strip()[-800:]
    return {"evaluator_failed": True, "error": f"{host()} gave no result (ssh exit {rc}): {tail}"}


NUMERIC = ("speedup_vs_bar", "candidate_ms", "bar_ms", "max_rel_residual", "other_cpus", "eval_s")


def max_other_cpus() -> float:
    """Mean CPUs other processes may keep busy during the timed rounds before the timing is the
    host's fault."""
    return float(os.environ.get("MULTIGRID_MAX_OTHER_CPUS", 0.5))


def evaluate(program_path: str, heldout_seed: int | None = None) -> dict:
    code = LANG_TAG.sub("", Path(program_path).read_text(), count=1)
    reason = check_source(code)
    if reason:
        return {"combined_score": 0.0, "error": reason}
    t0 = time.time()
    base = 0 if heldout_seed is None else 1000 * (int(heldout_seed) + 1)
    r = run_remote(code, "eval", base)
    if r.get("evaluator_failed"):
        return {"combined_score": 0.0, "evaluator_failed": 1.0, "error": r.get("error", "")}
    if not r.get("correct"):
        return {"combined_score": 0.0, "error": r.get("error", "incorrect")}
    if float(r.get("other_cpus", 0.0)) > max_other_cpus():   # a busy host slows the candidate and bar unequally
        return {"combined_score": 0.0, "evaluator_failed": 1.0, "other_cpus": float(r["other_cpus"]),
                "error": f"host busy: other processes kept {r['other_cpus']:.2f} CPUs busy while timing "
                         f"(limit {max_other_cpus():g}, MULTIGRID_MAX_OTHER_CPUS)"}
    out = {"combined_score": float(r["speedup_vs_bar"]), **{k: float(r[k]) for k in NUMERIC if k in r},
           "wall_s": round(time.time() - t0, 2)}
    if heldout_seed is not None:
        out["heldout_seed"] = int(heldout_seed)
    return out


def evaluate_stage1(program_path: str) -> dict:
    """No host: the static guard alone, so forbidden programs are rejected in milliseconds."""
    reason = check_source(LANG_TAG.sub("", Path(program_path).read_text(), count=1))
    return {"combined_score": 0.0, "error": reason} if reason else {"combined_score": 1.0}


def evaluate_stage2(program_path: str) -> dict:
    return evaluate(program_path)


def evaluate_heldout(program_path: str, seed: int = 0) -> dict:
    """Every instance (checks, stale check, timing) from seeds 1000 * (seed + 1) onward, a range
    the search (seeds 1-25) never uses, for ``oe-bedrock verify`` and ``remeasure`` (#105)."""
    return evaluate(program_path, heldout_seed=seed)


def summarize_bound(r: dict) -> dict:
    """U and the loose ceiling from one bound run: the harness's line plus hypre's lines."""
    ok = [h for h in r.get("hypre", []) if h.get("ok") and not h.get("error")]
    if not ok:
        raise RuntimeError("no hypre configuration solved every instance to the tolerance: "
                           + "; ".join(f"{h.get('label')} {h.get('config', '')}: {h.get('error', 'residual')}"
                                       for h in r.get("hypre", []))[:1500])
    best = min(ok, key=lambda h: h["median_ms"])
    bar_runs = r["bar_runs"]
    paired = statistics.median(b / h for b, h in zip(bar_runs, best["runs"]))
    return {"bar_ms": r["bar_ms"], "hypre_ms": best["median_ms"], "hypre_label": best["label"],
            "hypre_config": best["config"], "hypre_iters": best["iters"], "U": r["bar_ms"] / best["median_ms"],
            "U_paired": paired, "wu_ms": r["wu_ms"], "loose_ms": r["loose_ms"], "U_loose": r["U_loose"],
            "other_cpus": max([r.get("other_cpus", 0.0)] + [h.get("other_cpus", 0.0) for h in ok])}


def measure_bound() -> dict:
    """The bar and the work unit, then hypre on the same instances (the bound image), and U."""
    r = run_remote(INITIAL.read_text(), "bound", 0)
    if r.get("evaluator_failed") or not r.get("bound"):
        raise RuntimeError(f"bound measurement failed: {r.get('error', r)}")
    s = summarize_bound(r)
    if s["other_cpus"] > max_other_cpus():
        raise RuntimeError(f"host busy: other processes kept {s['other_cpus']:.2f} CPUs busy while timing")
    return {**r, **s}


def evaluate_bound() -> float:
    """U, in score units (the score of a candidate as fast as hypre), for ``oe-bedrock screen``."""
    return float(measure_bound()["U"])


CSV_HEADER = ("problem,bar_ms,bound_ms,bound_kind,headroom,host,hypre,wu_ms,loose_ms,U_loose,runs")


def headroom_row(runs: list[dict]) -> str:
    """One CSV row (as experiments/study/phase2b_headroom_cpu.csv) from several bound runs: medians,
    with the U range in the last column."""
    med = lambda k: statistics.median(x[k] for x in runs)   # noqa: E731
    us = sorted(x["U"] for x in runs)
    best = min(runs, key=lambda x: x["hypre_ms"])
    return (f"multigrid_vcoef_{runs[0].get('n', 127)}^3,{med('bar_ms'):.4f},{med('hypre_ms'):.4f},"
            f"achieved (hypre {best['hypre_label']} {best['hypre_config']}),{med('U'):.4f},"
            f"janus (i9-9960X; 16 cores; gcc 14.4.0),{best['hypre_label']} {best['hypre_config']},"
            f"{med('wu_ms'):.4f},{med('loose_ms'):.4f},{med('U_loose'):.4f},"
            f"median of {len(runs)} (U {us[0]:.2f}-{us[-1]:.2f})")


def prepare() -> int:
    """Make sure the host has the evaluation image (docker pull; or docker save | ssh HOST docker load)."""
    q = shlex.quote(image())
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", host(),
                        f"docker image inspect {q} >/dev/null 2>&1 || docker pull {q}; "
                        f"docker run --rm --network none {q} gcc --version | head -1"],
                       capture_output=True, text=True, timeout=1800)
    print((p.stdout + p.stderr).strip())
    return p.returncode


def prepare_bound() -> int:
    """Build the bound image on the host from image/Dockerfile, FROM the evaluation image (which
    must be there already). The hypre tarball is fetched here and checked against HYPRE_SHA256.
    A host without DNS (janus) still reaches the Debian mirror: each name in
    MULTIGRID_BUILD_ADD_HOSTS (default deb.debian.org) is resolved here and passed as --add-host."""
    with tempfile.TemporaryDirectory() as tmp:
        tarball = Path(tmp) / f"hypre-{HYPRE_VERSION}.tar.gz"
        with urllib.request.urlopen(HYPRE_URL, timeout=300) as resp:
            tarball.write_bytes(resp.read())
        digest = hashlib.sha256(tarball.read_bytes()).hexdigest()
        if digest != HYPRE_SHA256:
            print(f"hypre tarball sha256 {digest}, expected {HYPRE_SHA256}")
            return 1
        # USTAR with integer mtimes: docker build - decides that stdin is a context, not a
        # Dockerfile, from its first 1 KiB, which a PAX header (float mtime) pushes the first
        # real header out of.
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as t:
            for name, data in (("Dockerfile", (IMAGE_DIR / "Dockerfile").read_bytes()),
                               (tarball.name, tarball.read_bytes())):
                ti = tarfile.TarInfo(name)
                ti.size, ti.mode, ti.mtime = len(data), 0o644, int(time.time())
                t.addfile(ti, io.BytesIO(data))
    adds = []
    for name in os.environ.get("MULTIGRID_BUILD_ADD_HOSTS", "deb.debian.org").split():
        ip = sorted({a[4][0] for a in socket.getaddrinfo(name, 80, socket.AF_INET)})[0]
        adds.append(f"--add-host {shlex.quote(name)}:{ip}")
    cmd = (f"docker build --progress plain -t {shlex.quote(bound_image())} "
           f"--build-arg HYPRE_VERSION={HYPRE_VERSION} {' '.join(adds)} -")
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", host(), cmd], input=buf.getvalue(),
                       capture_output=True, timeout=3600)
    print((p.stdout + p.stderr).decode(errors="replace").strip()[-3000:])
    return p.returncode


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prepare":
        sys.exit(prepare())
    if cmd == "prepare-bound":
        sys.exit(prepare_bound())
    if cmd == "bound":
        print(json.dumps(measure_bound()))
    elif cmd == "headroom":
        runs = []
        for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 3):
            runs.append(measure_bound())
            print(json.dumps(runs[-1]), file=sys.stderr)      # every run in full, hypre's lines included
        print(CSV_HEADER)
        print(headroom_row(runs))
    elif cmd == "score" and len(sys.argv) > 2:
        print(json.dumps(evaluate(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)))
    else:
        sys.exit(__doc__)
