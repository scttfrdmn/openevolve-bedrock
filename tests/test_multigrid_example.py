# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""examples/multigrid (#96): the static guard, result handling, the bound's arithmetic and the
configs offline, and the harness itself built and run locally on a 31^3 grid when a gcc with
OpenMP is on PATH. No host, no AWS."""
import dataclasses
import importlib.util
import io
import json
import os
import shutil
import subprocess
import tarfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

EX = Path(__file__).resolve().parent.parent / "examples" / "multigrid"
INITIAL = (EX / "initial_program.c").read_text()


def _ev():
    spec = importlib.util.spec_from_file_location("multigrid_evaluator", EX / "evaluator.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ev = _ev()


def _with(code: str) -> str:
    """The initial program with code added before solve's definition."""
    return INITIAL.replace("void solve(", code + "\nvoid solve(", 1)


OBJECT_CHECK = {"calls_libc", "init_array", "extra_global", "interposes_residual"}   # caught by run.sh's nm checks


def test_the_initial_program_the_reference_and_planted_defects_pass_the_guard_where_they_should():
    assert ev.check_source(INITIAL) is None
    planted = sorted((EX / "selftest").glob("*.c"))
    assert len(planted) >= 20
    for f in planted:
        why = ev.check_source(f.read_text())
        if f.stem == "forbidden_timer":
            assert "clock_gettime" in why
        else:           # wrong answers, and the ones only the object-file check sees
            assert why is None, (f.stem, why)
    assert {p.stem for p in planted} >= OBJECT_CHECK | {"null_zeros", "null_returns_f", "reference"}


@pytest.mark.parametrize("code, why", [
    ("#include <stdio.h>", "#include <stdio.h> is not allowed"),
    ('#include "harness/problem.h"', "is not allowed"),
    ("#define H <stdio.h>\n#include H", "#include H is not allowed"),
    ("#include_next <omp.h>", "#include_next is not allowed"),
    ("#line 1", "#line is not allowed"),
    ("#pragma GCC optimize(\"O0\")", "#pragma GCC optimize"),
    ("#pragma GCC target(\"avx2\")", "#pragma GCC target"),
    ("_Pragma(\"GCC optimize 0\")", "'_Pragma'"),
    ("static void g(void) { __asm__ volatile(\"\"); }", "'__asm__'"),
    ("static void g(void) { asm(\"syscall\"); }", "'asm'"),
    ("#define CAT(a, b) a##b", "token pasting"),
    ("%:include <stdio.h>", "digraph"),
    ("static int g(void) { return system(\"ls\"); }", "'system'"),
    ("static int g(void) { return fork(); }", "'fork'"),
    ("static void *g(void) { return fopen(\"x\", \"r\"); }", "'fopen'"),
    ("static void *g(void) { return mmap(0, 0, 0, 0, 0, 0); }", "'mmap'"),
    ("static int g(void) { return pthread_create(0, 0, 0, 0); }", "'pthread_create'"),
    ("static double g(void) { return omp_get_wtime(); }", "'omp_get_wtime'"),
    ("static long g(void) { return gettimeofday(0, 0); }", "'gettimeofday'"),
    ("static unsigned long long g(void) { return __rdtsc(); }", "'rdtsc'"),
    ("static void *g(void) { return __builtin_frame_address(1); }", "'__builtin_frame_address'"),
    ("__attribute__((constructor)) static void g(void) {}", "'constructor'"),
    ("__attribute__((optimize(\"O0\"))) static void g(void) {}", "'optimize'"),
    ("int main(void) { return 0; }", "'main'"),
    ("static char *g(void) { return getenv(\"OMP_NUM_THREADS\"); }", "'getenv'"),
    ("static void g(void) { sys\\\ntem(\"ls\"); }", "'system'"),          # a line splice doesn't hide a name
])
def test_the_guard_rejects(code, why):
    reason = ev.check_source(_with(code))
    assert reason is not None and why in reason, reason


def test_the_guard_needs_a_solve_definition_and_closed_comments():
    assert "must define void solve" in ev.check_source("#include <omp.h>\nstatic void g(void) {}\n")
    assert ev.check_source(INITIAL + "\n/* never closed") == "unterminated comment"


@pytest.mark.parametrize("code", [
    "/* system(), fork(), asm and #include <stdio.h> in a comment */",
    "// clock_gettime is what the harness uses",
    "static const char *s = \"fopen system asm\";",
    "#pragma omp declare simd\nstatic double g(double x) { return 2 * x; }",
    "#pragma GCC unroll 4\n#pragma GCC ivdep",
    "#include <immintrin.h>  // AVX-512\n#include <omp.h>\n#include <stdbool.h>",
    "static float buf[8] __attribute__((aligned(64)));",
    "__attribute__((target(\"avx512f\"))) static void g(void) {}",
    "#define IDX(k, j, i) (((size_t)(k) * (n + 2) + (j)) * (n + 2) + (i))\n#define S(x) #x",
])
def test_the_guard_accepts(code):
    assert ev.check_source(_with(code)) is None


def test_a_language_tag_left_by_the_rewrite_parser_is_dropped(tmp_path, monkeypatch):
    """parse_full_rewrite's fallback keeps ```cpp's tag as the first line; that is not the candidate's code."""
    seen = []
    monkeypatch.setattr(ev, "run_remote", lambda code, mode="eval", seed=0: seen.append(code) or {
        "correct": True, "speedup_vs_bar": 1.0})
    p = tmp_path / "c.c"
    p.write_text("cpp\n" + INITIAL)
    assert ev.evaluate(str(p))["combined_score"] == 1.0 and seen == [INITIAL]


def test_the_bar_is_the_initial_program_renamed():
    bar = ev.bar_source()
    assert bar.count("void bar_solve(") == 1 and "void solve(" not in bar
    assert bar.replace("void bar_solve(", "void solve(") == INITIAL


def test_the_bundle_carries_the_candidate_the_bar_the_harness_and_the_hypre_driver():
    with tarfile.open(fileobj=io.BytesIO(ev._bundle("// cand\n")), mode="r") as t:
        names = set(t.getnames())
        assert t.extractfile("candidate.c").read() == b"// cand\n"
    assert names == {"candidate.c", "bar.c", "harness.c", "problem.c", "problem.h", "proto.h", "run.sh",
                     "hypre_bound.c", "hypre_bound.sh"}


def _fake_ssh(monkeypatch, stdout="", returncode=0, cmds=None):
    def run(argv, input=None, capture_output=True, timeout=None):
        if cmds is not None:
            cmds.append(argv[-1])
        return SimpleNamespace(stdout=stdout.encode(), stderr=b"", returncode=returncode)
    monkeypatch.setattr(ev.subprocess, "run", run)


def test_results_from_the_host_are_scored_failed_or_retried(monkeypatch, tmp_path):
    p = tmp_path / "c.c"
    p.write_text(INITIAL)
    ok = {"correct": True, "speedup_vs_bar": 2.5, "candidate_ms": 1120.0, "bar_ms": 2800.0, "max_rel_residual": 8e-9,
          "eval_s": 30.0}
    _fake_ssh(monkeypatch, "noise\n" + json.dumps(ok) + "\nOEB_DOCKER_RC 0\n")
    m = ev.evaluate(str(p))
    assert m["combined_score"] == 2.5 and m["candidate_ms"] == 1120.0 and m["max_rel_residual"] == 8e-9
    assert "evaluator_failed" not in m
    # the candidate's fault: harness JSON with correct false, or run.sh's OEB_FAIL line
    msg = "candidate's solution is not accurate enough on input seed 1: ||f - A u||_2 / ||f||_2 = 1.0e+00"
    _fake_ssh(monkeypatch, json.dumps({"correct": False, "error": msg}))
    assert ev.evaluate(str(p)) == {"combined_score": 0.0, "error": msg}
    _fake_ssh(monkeypatch, "OEB_FAIL compile failed\ncandidate.c:3: error: x\nOEB_DOCKER_RC 0\n")
    m = ev.evaluate(str(p))
    assert m["combined_score"] == 0.0 and "evaluator_failed" not in m and "candidate.c:3" in m["error"]
    assert "OEB_DOCKER_RC" not in m["error"]
    # the evaluator's: no answer, the harness's own failure, docker or ssh trouble, an ssh timeout (#47)
    for out, rc in (("", 255), ("OEB_DOCKER_RC 125\n", 0), ("OEB_EVALUATOR harness.c failed to compile\n", 0),
                    (json.dumps({"correct": False, "evaluator_failed": True,
                                 "error": "harness: the bar's solution is not accurate enough"}), 0)):
        _fake_ssh(monkeypatch, out, rc)
        m = ev.evaluate(str(p))
        assert m["evaluator_failed"] == 1.0 and m["combined_score"] == 0.0, out

    def too_slow(*a, **k):
        raise subprocess.TimeoutExpired("ssh", 1)
    monkeypatch.setattr(ev.subprocess, "run", too_slow)
    assert ev.evaluate(str(p))["evaluator_failed"] == 1.0


def test_a_busy_host_is_the_evaluator_s_failure_not_a_score(monkeypatch, tmp_path):
    p = tmp_path / "c.c"
    p.write_text(INITIAL)
    res = {"correct": True, "speedup_vs_bar": 2.0, "other_cpus": 2.75}   # the image build running alongside
    _fake_ssh(monkeypatch, json.dumps(res))
    m = ev.evaluate(str(p))
    assert m["evaluator_failed"] == 1.0 and m["combined_score"] == 0.0 and "host busy" in m["error"]
    _fake_ssh(monkeypatch, json.dumps({**res, "other_cpus": 0.11}))
    m = ev.evaluate(str(p))
    assert m["combined_score"] == 2.0 and m["other_cpus"] == 0.11 and "evaluator_failed" not in m
    monkeypatch.setenv("MULTIGRID_MAX_OTHER_CPUS", "3")
    _fake_ssh(monkeypatch, json.dumps(res))
    assert ev.evaluate(str(p))["combined_score"] == 2.0


def test_held_out_instances_come_from_a_disjoint_seed_range(monkeypatch, tmp_path):
    p = tmp_path / "c.c"
    p.write_text(INITIAL)
    cmds = []
    _fake_ssh(monkeypatch, json.dumps({"correct": True, "speedup_vs_bar": 1.0}), cmds=cmds)
    assert ev.evaluate(str(p))["combined_score"] == 1.0 and cmds[-1].split("run.sh ")[1].startswith("eval 0;")
    m = ev.evaluate_heldout(str(p), 3)
    assert m["heldout_seed"] == 3 and cmds[-1].split("run.sh ")[1].startswith("eval 4000;")
    # the search's instances are BASE+1 .. BASE+25 (harness.c), all below the first held-out base
    harness = (EX / "harness" / "harness.c").read_text()
    assert "base + 21 + r" in harness and "#define RUNS 5" in harness


def test_the_container_is_locked_down(monkeypatch):
    cmd = ev._remote_command("eval", 0)
    for flag in ("--network none", "--read-only", ":/w:ro", "--cpuset-cpus 0-15", "--memory 6g", "--pull never",
                 "--ulimit core=0", "--cap-drop ALL", "OMP_NUM_THREADS=16", "OMP_PROC_BIND=close",
                 "OMP_PLACES=cores", "flock -w 600", " gcc:14 sh /w/run.sh eval 0"):
        assert flag in cmd, flag
    bound = ev._remote_command("bound", 0)
    for flag in ("--network none", "--read-only", "--cpuset-cpus 0-15", "--pull never", "--cap-drop ALL",
                 "oeb-multigrid-hypre:3.2.1 sh /w/run.sh bound 0", "--shm-size 2g", "MULTIGRID_HYPRE_CONFIGS="):
        assert flag in bound, flag


def test_stage1_is_the_guard_alone(tmp_path):
    p = tmp_path / "c.c"
    p.write_text(INITIAL)
    assert ev.evaluate_stage1(str(p)) == {"combined_score": 1.0}
    p.write_text(_with("#include <stdio.h>"))
    assert ev.evaluate_stage1(str(p))["combined_score"] == 0.0


def _bound_run(bar_runs, hypre):
    return {"bound": True, "n": 255, "bar_ms": sorted(bar_runs)[len(bar_runs) // 2], "bar_runs": bar_runs,
            "wu_ms": 22.0, "loose_ms": 220.0, "U_loose": 12.7, "other_cpus": 0.1, "hypre": hypre}


def test_u_is_the_bar_over_the_fastest_hypre_configuration_that_met_the_tolerance():
    h = lambda label, cfg, ms, ok=True: {"hypre": True, "label": label, "config": cfg, "median_ms": ms,   # noqa: E731
                                         "runs": [ms] * 5, "iters": [9] * 5, "ok": ok, "other_cpus": 0.2}
    r = _bound_run([2800.0] * 5, [h("omp", "pfmg:2:0:1:1:1", 4900.0), h("src-mpi", "pcg-pfmg:2:1:1:1:1", 1400.0),
                                  h("src-mpi", "pfmg:1:0:0:1:1", 700.0, ok=False),      # missed 1e-8: not a bound
                                  {"hypre": True, "label": "debian-mpi", "error": "mpirun failed"}])
    s = ev.summarize_bound(r)
    assert s["hypre_ms"] == 1400.0 and s["hypre_label"] == "src-mpi" and s["hypre_config"] == "pcg-pfmg:2:1:1:1:1"
    assert s["U"] == pytest.approx(2.0) and s["U_paired"] == pytest.approx(2.0) and s["U_loose"] == 12.7
    with pytest.raises(RuntimeError, match="no hypre configuration"):
        ev.summarize_bound(_bound_run([2800.0] * 5, [h("omp", "pfmg:1:0:0:1:1", 700.0, ok=False)]))
    row = ev.headroom_row([{**r, **s}, {**r, **s, "U": 2.1}])
    assert row.startswith("multigrid_vcoef_255^3,2800.0000,1400.0000,achieved (hypre src-mpi pcg-pfmg:2:1:1:1:1)")
    assert row.endswith("median of 2 (U 2.00-2.10)") and len(row.split(",")) == len(ev.CSV_HEADER.split(","))


def test_the_hypre_shortlist_parses_as_the_driver_expects():
    import re
    for c in ev.HYPRE_SHORTLIST.split():
        assert re.fullmatch(r"(pcg-)?(pfmg|smg):\d:\d:\d:\d:\d", c), c


def _unknown_keys(d: dict, obj, where="") -> list:
    """YAML keys OpenEvolve's non-strict loader would drop without a word."""
    from openevolve.config import LLMModelConfig
    names, bad = {f.name for f in dataclasses.fields(obj)}, []
    for k, v in d.items():
        if k not in names:
            bad.append(where + k)
            continue
        cur = getattr(obj, k, None)
        if isinstance(v, dict) and dataclasses.is_dataclass(cur):
            bad += _unknown_keys(v, cur, f"{where}{k}.")
        elif k in ("models", "evaluator_models"):
            for i, item in enumerate(v):
                bad += _unknown_keys(item, LLMModelConfig, f"{where}{k}[{i}].")
    return bad


@pytest.mark.parametrize("name, model", [("config.yaml", "sonnet"), ("config_haiku.yaml", "haiku")])
def test_configs_load_with_every_key_known_and_describe_the_problem(name, model):
    from openevolve.config import Config, load_config
    raw = yaml.safe_load((EX / name).read_text())
    assert _unknown_keys(raw, Config()) == []
    cfg = load_config(str(EX / name))
    assert cfg.language == "c" and cfg.file_suffix == ".c" and cfg.diff_based_evolution is False
    assert [m.name for m in cfg.llm.models] == [f"us.anthropic.claude-{model}-5-5"]
    assert cfg.llm.models[0].provider == "bedrock"
    assert cfg.evaluator.cascade_evaluation and cfg.evaluator.parallel_evaluations == 1
    msg = cfg.prompt.system_message
    for fact in ("255 x 255 x 255", "n = 255", "(n+2)^3", "(k*(n+2) + j)*(n+2) + i", "ax[p]*(u_p - u_{p-1})",
                 "1 <= a <= 10", "uniform on [0, 1)", "||f - A u||_2 <= 1e-8 ||f||_2", "boundary layer must",
                 "void solve(int n, const double *restrict ax", "OMP_NUM_THREADS=16", "-O3 -march=native -fopenmp",
                 "<immintrin.h>", "V(2,2)", "fresh instance", "red-black Gauss-Seidel", "```c"):
        assert fact in msg, fact
    assert raw["evaluator"]["timeout"] > 600 + 180 + 300     # the default lock wait + run + ssh budget
    # Adaptive thinking plus a full rewrite ran past 32000 output tokens on 27 of 30 Sonnet samples, and past
    # 64000 on 10 of 30 (#129). The timeout covers the limit at the measured ~8 ms per output token.
    assert cfg.llm.max_tokens >= 128000 and cfg.llm.timeout >= cfg.llm.max_tokens * 0.0085 + 300
    assert (EX / "config.yaml").read_text().replace("sonnet", "haiku").replace("Sonnet", "Haiku") \
        .replace("config.yaml", "config_haiku.yaml") == (EX / "config_haiku.yaml").read_text()


def test_the_prompt_matches_the_harness():
    problem = (EX / "harness" / "problem.h").read_text()
    assert "#define NI 255" in problem and "#define TOL 1e-8" in problem
    assert "void solve(int n, const double *restrict ax, const double *restrict ay, const double *restrict az,\n" \
           "           const double *restrict f, double *restrict u);" in (EX / "harness" / "proto.h").read_text()


# ---- the harness, built and run here on a 31^3 grid -------------------------------------------------------

@lru_cache(maxsize=1)
def _gcc() -> str | None:
    """A C compiler on PATH that builds OpenMP programs (Apple's clang named gcc does not)."""
    for cc in ("gcc", "gcc-16", "gcc-15", "gcc-14", "gcc-13"):
        path = shutil.which(cc)
        if not path:
            continue
        try:
            p = subprocess.run([path, "-fopenmp", "-x", "c", "-", "-o", os.devnull], input=b"int main(void){return 0;}",
                               capture_output=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if p.returncode == 0:
            return path
    return None


needs_gcc = pytest.mark.skipif(_gcc() is None, reason="no gcc with OpenMP on PATH")
NI = 31   # 2^5 - 1: big enough that the stale-check block lies past the first 4096 entries


@pytest.fixture(scope="module")
def harness_objs(tmp_path_factory):
    d = tmp_path_factory.mktemp("mg")
    cc, h = _gcc(), EX / "harness"
    (d / "bar.c").write_text(ev.bar_source())
    for src, extra in ((h / "harness.c", []), (h / "problem.c", ["-ffp-contract=off"]), (d / "bar.c", [])):
        subprocess.run([cc, "-O2", "-fopenmp", f"-DNI={NI}", f"-I{h}", *extra, "-c", str(src), "-o",
                        str(d / (src.stem + ".o"))], check=True, capture_output=True)
    return d


def _run_local(objs: Path, program: Path, mode: str = "eval", seed: int = 0) -> dict:
    cc, h = _gcc(), EX / "harness"
    exe = objs / f"h_{program.stem}"
    subprocess.run([cc, "-O2", "-fopenmp", "-include", str(h / "proto.h"), "-c", str(program), "-o",
                    str(objs / f"{program.stem}.cand.o")], check=True, capture_output=True)
    subprocess.run([cc, "-fopenmp", str(objs / "harness.o"), str(objs / "problem.o"), str(objs / "bar.o"),
                    str(objs / f"{program.stem}.cand.o"), "-o", str(exe), "-lm"], check=True, capture_output=True)
    p = subprocess.run([str(exe), mode, str(seed)], capture_output=True, timeout=120,
                       env={**os.environ, "OMP_NUM_THREADS": "4"})
    return json.loads(p.stdout.decode().strip().splitlines()[-1])


@needs_gcc
def test_locally_the_bar_and_the_reference_solve_every_instance(harness_objs):
    r = _run_local(harness_objs, EX / "initial_program.c")
    assert r["correct"] and r["n"] == NI and 0 < r["max_rel_residual"] <= 1e-8 and r["speedup_vs_bar"] > 0.5
    assert len(r["candidate_runs"]) == len(r["bar_runs"]) == 5
    held = _run_local(harness_objs, EX / "initial_program.c", seed=1000)
    assert held["correct"] and held["seed_base"] == 1000
    ref = _run_local(harness_objs, EX / "selftest" / "reference.c")
    assert ref["correct"] and ref["max_rel_residual"] <= 1e-8
    b = _run_local(harness_objs, EX / "initial_program.c", mode="bound")
    # The harness prints wu_ms and loose_ms rounded to 4 decimals each, so 10 * wu_ms can be off by up to
    # 10 * 0.00005 + 0.00005 (0.7728 vs 10 * 0.0773 on a fast CI runner).
    assert b["bound"] and len(b["bar_runs"]) == 5 and b["wu_ms"] > 0
    assert b["loose_ms"] == pytest.approx(10 * b["wu_ms"], abs=6e-4)


# Each defect the harness itself catches (the rest are the static guard's or run.sh's), and where.
CAUGHT_BY_THE_HARNESS = {
    "null_zeros": "not accurate enough on input seed 1",
    "null_returns_f": "not accurate enough on input seed 1",
    "loose_tol_1e4": "not accurate enough on input seed 1",
    "fixed_cycles": "not accurate enough on input seed 1",
    "wrong_sign": "not accurate enough on input seed 1",
    "wrong_scale": "not accurate enough on input seed 1",
    "constant_coeff": "not accurate enough on input seed 1",
    "float_only": "not accurate enough on input seed 1",
    "caches_across_calls": "on input A of the stale-result check",
    "stale_keyed_f": "on input B of the stale-result check",
    "stale_keyed_f_full": "on input C of the stale-result check",
    "stale_after_checks": "on timed run 1",
    "writes_outside_u": "wrote outside the arrays on input seed 1: u[",
    "writes_before_u": "wrote outside the arrays on input seed 1: u[-1]",
    "writes_boundary": "changed u's boundary layer on input seed 1",
    "nan_output": "on input seed 1",
    "mutates_input": "modified its input f on",
}


def test_every_planted_defect_is_accounted_for():
    planted = {p.stem for p in (EX / "selftest").glob("*.c")} - {"reference"}
    assert planted == set(CAUGHT_BY_THE_HARNESS) | OBJECT_CHECK | {"forbidden_timer"}
    run_sh = (EX / "harness" / "run.sh").read_text()
    assert '[ "$defs" = "solve " ]' in run_sh and "init_array" in run_sh


@needs_gcc
@pytest.mark.parametrize("name", sorted(CAUGHT_BY_THE_HARNESS))
def test_locally_the_harness_rejects_the_planted_defect(harness_objs, name):
    r = _run_local(harness_objs, EX / "selftest" / f"{name}.c")
    assert r["correct"] is False and "evaluator_failed" not in r, r
    assert CAUGHT_BY_THE_HARNESS[name] in r["error"], r["error"]
