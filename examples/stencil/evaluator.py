# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""
Evaluator for evolving a CPU stencil in C (issue #95, a phase-2b candidate for #92).

The problem: 8 Jacobi sweeps of a 27-point stencil on a 256^3 float64 grid, boundary cells fixed
at their input values, coefficients 0.4 (centre), 0.05 (6 faces), 0.02 (12 edges), 0.0075
(8 corners). A candidate is a C file defining

    void stencil(const double *restrict in, double *restrict out, double *restrict tmp, int n, int steps)

with the result in ``out`` (``tmp`` is n^3 doubles of scratch). It may use OpenMP and
``immintrin.h``. The score is relative to the initial program (one sweep at a time, the outer
loop under ``#pragma omp parallel for``), built with the same flags and timed in the same process:

    combined_score = bar_ms / candidate_ms

``harness/harness.c`` is the fixed main: correctness on two seeds, a stale-result check (input A,
then B differing from A only inside), NaN-filled outputs before every call, the input checked
unchanged, and every warm-up and timed call's output checked; then median timing against the
bar with the input reset and the cache evicted before each call. Relative tolerance 1e-10.

A candidate scores 0 if the static guard here rejects it (headers outside a whitelist, inline
asm, process, file or timer APIs, token pasting, compiler-option pragmas), if its object file
defines a global symbol other than ``stencil``, calls anything but the OpenMP runtime, memory and
math functions, or adds startup code (``harness/run.sh``), if it fails to compile, crashes,
times out, or gives a wrong answer on any check. If the host, SSH or the container gives no
answer, the result carries ``evaluator_failed: 1.0`` so the integrity layer retries it (#47).

Evaluation runs on an x86_64 host over SSH, in a container (``gcc:14``) with no network, a
read-only root and source mount, 6 GB of memory, cores 0-15 (one hardware thread each),
``OMP_NUM_THREADS=16 OMP_PROC_BIND=close OMP_PLACES=cores``, ``-O3 -march=native -fopenmp``. A
lock on the host runs one evaluation at a time. ``evaluate_bound`` measures the STREAM-copy and
AVX-512 FMA ceilings there and returns U = bar_ms / bound_ms.

Environment (all optional):

    STENCIL_HOST          ssh target (default janus.local)
    STENCIL_IMAGE         container image (default gcc:14)
    STENCIL_CPUS          --cpuset-cpus (default 0-15: one hardware thread per core on janus)
    STENCIL_REMOTE_DIR    work directory under ~ on the host (default oeb-stencil)
    STENCIL_RUN_TIMEOUT   seconds for the harness run inside the container (default 180)
    STENCIL_MAX_OTHER_CPUS  mean CPUs other processes may use during the timed rounds (default 0.5);
                          above it the result is an evaluator failure, retried, not a score
    STENCIL_LOCK_WAIT     seconds to wait for another evaluation on the host (default 600), so the
                          worst case (~1080 s, with the run timeout) ends inside the configs'
                          1200 s evaluator timeout and a wait is retried, not scored 0

    python examples/stencil/evaluator.py prepare           # pull the image on the host
    python examples/stencil/evaluator.py bound             # ceilings, bar, U
    python examples/stencil/evaluator.py score PROGRAM.c [HELDOUT_SEED]
"""

from __future__ import annotations

import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "harness"
INITIAL = HERE / "initial_program.c"
HARNESS_FILES = ("harness.c", "ceilings.c", "proto.h", "run.sh")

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
DEFINES_STENCIL = re.compile(r"\bvoid\s+stencil\s*\(")
LANG_TAG = re.compile(r"\A\s*(?:c|C|cpp|c\+\+|h)[ \t]*\n")   # parse_full_rewrite's fallback keeps ```cpp's tag


def host() -> str:
    return os.environ.get("STENCIL_HOST", "janus.local")


def image() -> str:
    return os.environ.get("STENCIL_IMAGE", "gcc:14")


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
    if not DEFINES_STENCIL.search(bare):
        return "the program must define void stencil(const double *in, double *out, double *tmp, int n, int steps)"
    return None


def bar_source() -> str:
    """The bar: the initial program with stencil renamed bar_stencil (its helpers are static)."""
    src, k = DEFINES_STENCIL.subn("void bar_stencil(", INITIAL.read_text())
    assert k == 1, "initial_program.c must define stencil exactly once"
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


def _remote_command(mode: str, seed: int) -> str:
    root = shlex.quote(os.environ.get("STENCIL_REMOTE_DIR", "oeb-stencil"))
    run_t = int(os.environ.get("STENCIL_RUN_TIMEOUT", 180))
    wait = int(os.environ.get("STENCIL_LOCK_WAIT", 600))
    docker = (f"docker run --rm --name \"$name\" --pull never --network none --read-only "
              f"--tmpfs /tmp:rw,exec,size=512m --memory 6g --memory-swap 6g --pids-limit 512 --ulimit core=0 "
              f"--cpuset-cpus {shlex.quote(os.environ.get('STENCIL_CPUS', '0-15'))} "
              f"--cap-drop ALL --security-opt no-new-privileges -u \"$(id -u):$(id -g)\" "
              f"-e OMP_NUM_THREADS=16 -e OMP_PROC_BIND=close -e OMP_PLACES=cores -e STENCIL_RUN_TIMEOUT={run_t} "
              f"-v \"$d\":/w:ro {shlex.quote(image())} sh /w/run.sh {mode} {int(seed)}")
    return (f"set -u; root=~/{root}; mkdir -p \"$root\" && d=$(mktemp -d \"$root/e.XXXXXX\") || exit 3; "
            f"trap 'rm -rf \"$d\"' EXIT; tar -x -C \"$d\" && chmod -R a+rX \"$d\" || exit 3; "
            f"name=oeb-stencil-${{d##*.}}; "
            f"flock -w {wait} \"$root/lock\" timeout -k 10 {run_t + 240} {docker}; rc=$?; "
            f"docker rm -f \"$name\" >/dev/null 2>&1; echo \"OEB_DOCKER_RC $rc\"")


def run_remote(code: str, mode: str = "eval", seed: int = 0) -> dict:
    """The harness's JSON, or {"correct": False, "error"} for the candidate's failure, or
    {"evaluator_failed": True, "error"} when the host, SSH or the container gave no answer."""
    budget = int(os.environ.get("STENCIL_LOCK_WAIT", 600)) + int(os.environ.get("STENCIL_RUN_TIMEOUT", 180)) + 300
    try:
        p = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host(),
                            _remote_command(mode, seed)], input=_bundle(code), capture_output=True, timeout=budget)
    except subprocess.TimeoutExpired:
        return {"evaluator_failed": True, "error": f"no answer from {host()} within {budget} s"}
    out = p.stdout.decode(errors="replace")
    lines = out.splitlines()
    for i, l in enumerate(lines):     # run.sh prints either this (then a log tail) or the harness's JSON
        if l.startswith("OEB_FAIL "):
            detail = "\n".join(x for x in lines[i + 1:] if not x.startswith("OEB_DOCKER_RC"))
            return {"correct": False, "error": (l[len("OEB_FAIL "):] + ("\n" + detail if detail else ""))[:1500]}
    js = next((l for l in reversed(lines) if l.startswith("{")), None)
    if js is not None:
        try:
            return json.loads(js)
        except json.JSONDecodeError:
            pass
    tail = (out + p.stderr.decode(errors="replace")).strip()[-800:]
    return {"evaluator_failed": True, "error": f"{host()} gave no result (ssh exit {p.returncode}): {tail}"}


NUMERIC = ("speedup_vs_bar", "candidate_ms", "bar_ms", "candidate_gflops", "candidate_GBps", "other_cpus", "eval_s")


def max_other_cpus() -> float:
    """Mean CPUs other processes may keep busy during the timed rounds before the timing is the
    host's fault."""
    return float(os.environ.get("STENCIL_MAX_OTHER_CPUS", 0.5))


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
                         f"(limit {max_other_cpus():g}, STENCIL_MAX_OTHER_CPUS)"}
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
    """Every input (checks, stale check, timing) from seeds 1000 * (seed + 1) onward, a range the
    search (seeds 0-12) never uses, for ``oe-bedrock verify`` and ``remeasure`` (#105)."""
    return evaluate(program_path, heldout_seed=seed)


def measure_bound() -> dict:
    """Copy and FMA ceilings, the bar, bound_ms = max(bytes / copy, flops / FMA) and U, on the host."""
    r = run_remote(INITIAL.read_text(), "bound", 0)
    if r.get("evaluator_failed") or not r.get("bound"):
        raise RuntimeError(f"bound measurement failed: {r.get('error', r)}")
    if float(r.get("other_cpus", 0.0)) > max_other_cpus():
        raise RuntimeError(f"host busy: other processes kept {r['other_cpus']:.2f} CPUs busy while timing the bar")
    return r


def evaluate_bound() -> float:
    """U, in score units (the score of a candidate at the bound), for ``oe-bedrock screen``."""
    return float(measure_bound()["U"])


def prepare() -> int:
    """Make sure the host has the image (docker pull; or docker save | ssh HOST docker load)."""
    q = shlex.quote(image())
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", host(),
                        f"docker image inspect {q} >/dev/null 2>&1 || docker pull {q}; "
                        f"docker run --rm --network none {q} gcc --version | head -1"],
                       capture_output=True, text=True, timeout=1800)
    print((p.stdout + p.stderr).strip())
    return p.returncode


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prepare":
        sys.exit(prepare())
    if cmd == "bound":
        print(json.dumps(measure_bound()))
    elif cmd == "score" and len(sys.argv) > 2:
        print(json.dumps(evaluate(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)))
    else:
        sys.exit(__doc__)
