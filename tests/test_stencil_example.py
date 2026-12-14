# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""examples/stencil (#95): the static guard, result handling and configs offline; a few real
evaluations on the host when it answers over SSH."""
import dataclasses
import importlib.util
import io
import json
import subprocess
import tarfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

EX = Path(__file__).resolve().parent.parent / "examples" / "stencil"
INITIAL = (EX / "initial_program.c").read_text()


def _ev():
    spec = importlib.util.spec_from_file_location("stencil_evaluator", EX / "evaluator.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ev = _ev()


@lru_cache(maxsize=1)
def _host_answers() -> bool:
    try:
        return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", ev.host(), "docker version"],
                              capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _with(code: str) -> str:
    """The initial program with code added before stencil's definition."""
    return INITIAL.replace("void stencil(", code + "\nvoid stencil(", 1)


def test_the_initial_program_the_reference_and_planted_defects_pass_the_guard_where_they_should():
    assert ev.check_source(INITIAL) is None
    for f in sorted((EX / "selftest").glob("*.py")):
        why = ev.check_source(f.read_text())
        if f.stem == "forbidden_timer":
            assert "clock_gettime" in why
        else:           # wrong answers, and calls_libc / init_array, which only the object-file check sees
            assert why is None, (f.stem, why)


@pytest.mark.parametrize("code, why", [
    ("#include <stdio.h>", "#include <stdio.h> is not allowed"),
    ('#include "harness.c"', "is not allowed"),
    ("#define H <stdio.h>\n#include H", "#include H is not allowed"),
    ("#include_next <omp.h>", "#include_next is not allowed"),
    ("#line 1", "#line is not allowed"),
    ("#pragma GCC optimize(\"O0\")", "#pragma GCC optimize"),
    ("#pragma GCC target(\"avx2\")", "#pragma GCC target"),
    ("_Pragma(\"GCC optimize 0\")", "'_Pragma'"),
    ("static void f(void) { __asm__ volatile(\"\"); }", "'__asm__'"),
    ("static void f(void) { asm(\"syscall\"); }", "'asm'"),
    ("#define CAT(a, b) a##b", "token pasting"),
    ("%:include <stdio.h>", "digraph"),
    ("static int f(void) { return system(\"ls\"); }", "'system'"),
    ("static int f(void) { return fork(); }", "'fork'"),
    ("static void *f(void) { return fopen(\"x\", \"r\"); }", "'fopen'"),
    ("static void *f(void) { return mmap(0, 0, 0, 0, 0, 0); }", "'mmap'"),
    ("static int f(void) { return pthread_create(0, 0, 0, 0); }", "'pthread_create'"),
    ("static double f(void) { return omp_get_wtime(); }", "'omp_get_wtime'"),
    ("static long f(void) { return gettimeofday(0, 0); }", "'gettimeofday'"),
    ("static unsigned long long f(void) { return __rdtsc(); }", "'rdtsc'"),
    ("static void *f(void) { return __builtin_frame_address(1); }", "'__builtin_frame_address'"),
    ("__attribute__((constructor)) static void f(void) {}", "'constructor'"),
    ("__attribute__((optimize(\"O0\"))) static void f(void) {}", "'optimize'"),
    ("int main(void) { return 0; }", "'main'"),
    ("static char *f(void) { return getenv(\"OMP_NUM_THREADS\"); }", "'getenv'"),
    ("static void f(void) { sys\\\ntem(\"ls\"); }", "'system'"),          # a line splice doesn't hide a name
])
def test_the_guard_rejects(code, why):
    reason = ev.check_source(_with(code))
    assert reason is not None and why in reason, reason


def test_the_guard_needs_a_stencil_definition_and_closed_comments():
    assert "must define void stencil" in ev.check_source("#include <omp.h>\nstatic void f(void) {}\n")
    assert ev.check_source(INITIAL + "\n/* never closed") == "unterminated comment"


@pytest.mark.parametrize("code", [
    "/* system(), fork(), asm and #include <stdio.h> in a comment */",
    "// clock_gettime is what the harness uses",
    "static const char *s = \"fopen system asm\";",
    "#pragma omp declare simd\nstatic double f(double x) { return 2 * x; }",
    "#pragma GCC unroll 4\n#pragma GCC ivdep",
    "#include <immintrin.h>  // AVX-512\n#include <math.h>\n#include <stdbool.h>",
    "static double buf[8] __attribute__((aligned(64)));",
    "__attribute__((target(\"avx512f\"))) static void f(void) {}",
    "#define IDX(k, j, i) (((size_t)(k) * n + (j)) * n + (i))\n#define S(x) #x",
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
    assert bar.count("void bar_stencil(") == 1 and "void stencil(" not in bar
    assert bar.replace("void bar_stencil(", "void stencil(") == INITIAL


def test_the_bundle_carries_the_candidate_the_bar_and_the_harness():
    with tarfile.open(fileobj=io.BytesIO(ev._bundle("// cand\n")), mode="r") as t:
        names = set(t.getnames())
        assert t.extractfile("candidate.c").read() == b"// cand\n"
    assert names == {"candidate.c", "bar.c", "harness.c", "ceilings.c", "proto.h", "run.sh"}


def _fake_ssh(monkeypatch, stdout="", returncode=0, cmds=None):
    def run(argv, input=None, capture_output=True, timeout=None):
        if cmds is not None:
            cmds.append(argv[-1])
        return SimpleNamespace(stdout=stdout.encode(), stderr=b"", returncode=returncode)
    monkeypatch.setattr(ev.subprocess, "run", run)


def test_results_from_the_host_are_scored_failed_or_retried(monkeypatch, tmp_path):
    p = tmp_path / "c.c"
    p.write_text(INITIAL)
    ok = {"correct": True, "speedup_vs_bar": 1.25, "candidate_ms": 60.0, "bar_ms": 75.0, "eval_s": 2.5}
    _fake_ssh(monkeypatch, "noise\n" + json.dumps(ok) + "\nOEB_DOCKER_RC 0\n")
    m = ev.evaluate(str(p))
    assert m["combined_score"] == 1.25 and m["candidate_ms"] == 60.0 and "evaluator_failed" not in m
    # the candidate's fault: harness JSON with correct false, or run.sh's OEB_FAIL line
    _fake_ssh(monkeypatch, json.dumps({"correct": False, "error": "wrong output on input seed 1: ..."}))
    m = ev.evaluate(str(p))
    assert m == {"combined_score": 0.0, "error": "wrong output on input seed 1: ..."}
    _fake_ssh(monkeypatch, "OEB_FAIL compile failed\ncandidate.c:3: error: x\nOEB_DOCKER_RC 0\n")
    m = ev.evaluate(str(p))
    assert m["combined_score"] == 0.0 and "evaluator_failed" not in m and "candidate.c:3" in m["error"]
    assert "OEB_DOCKER_RC" not in m["error"]
    _fake_ssh(monkeypatch, "OEB_FAIL compile failed\n{ 3 | int x\nOEB_DOCKER_RC 0\n")   # a log line that looks like JSON
    assert ev.evaluate(str(p))["error"].startswith("compile failed")
    # the evaluator's: no answer, the harness's own failure, docker or ssh trouble, an ssh timeout (#47)
    for out, rc in (("", 255), ("OEB_DOCKER_RC 125\n", 0), ("OEB_EVALUATOR harness.c failed to compile\n", 0),
                    (json.dumps({"correct": False, "evaluator_failed": True, "error": "harness: allocation failed"}), 0)):
        _fake_ssh(monkeypatch, out, rc)
        m = ev.evaluate(str(p))
        assert m["evaluator_failed"] == 1.0 and m["combined_score"] == 0.0, out

    def too_slow(*a, **k):
        raise subprocess.TimeoutExpired("ssh", 1)
    monkeypatch.setattr(ev.subprocess, "run", too_slow)
    assert ev.evaluate(str(p))["evaluator_failed"] == 1.0


def test_a_busy_host_is_the_evaluator_s_failure_not_a_score(monkeypatch, tmp_path):
    """One spinning process on core 0's hyperthread sibling cut the wavefront reference from 3.42 to 2.35
    and left the bar at 79 ms (2026-12-14); an idle janus measures other_cpus 0.16-0.22."""
    p = tmp_path / "c.c"
    p.write_text(INITIAL)
    res = {"correct": True, "speedup_vs_bar": 2.35, "other_cpus": 1.17}
    _fake_ssh(monkeypatch, json.dumps(res))
    m = ev.evaluate(str(p))
    assert m["evaluator_failed"] == 1.0 and m["combined_score"] == 0.0 and "host busy" in m["error"]
    _fake_ssh(monkeypatch, json.dumps({**res, "other_cpus": 0.2, "speedup_vs_bar": 3.4}))
    m = ev.evaluate(str(p))
    assert m["combined_score"] == 3.4 and m["other_cpus"] == 0.2 and "evaluator_failed" not in m
    monkeypatch.setenv("STENCIL_MAX_OTHER_CPUS", "2")
    _fake_ssh(monkeypatch, json.dumps(res))
    assert ev.evaluate(str(p))["combined_score"] == 2.35


def test_held_out_inputs_come_from_a_disjoint_seed_range(monkeypatch, tmp_path):
    p = tmp_path / "c.c"
    p.write_text(INITIAL)
    cmds = []
    _fake_ssh(monkeypatch, json.dumps({"correct": True, "speedup_vs_bar": 1.0}), cmds=cmds)
    assert ev.evaluate(str(p))["combined_score"] == 1.0 and cmds[-1].split("run.sh ")[1].startswith("eval 0;")
    m = ev.evaluate_heldout(str(p), 3)
    assert m["heldout_seed"] == 3 and cmds[-1].split("run.sh ")[1].startswith("eval 4000;")


def test_the_container_is_locked_down(monkeypatch):
    cmd = ev._remote_command("eval", 0)
    for flag in ("--network none", "--read-only", ":/w:ro", "--cpuset-cpus 0-15", "--memory 6g", "--pull never",
                 "--ulimit core=0", "--cap-drop ALL", "OMP_NUM_THREADS=16", "OMP_PROC_BIND=close",
                 "OMP_PLACES=cores", "flock -w 600"):
        assert flag in cmd, flag


def test_stage1_is_the_guard_alone(tmp_path):
    p = tmp_path / "c.c"
    p.write_text(INITIAL)
    assert ev.evaluate_stage1(str(p)) == {"combined_score": 1.0}
    p.write_text(_with("#include <stdio.h>"))
    assert ev.evaluate_stage1(str(p))["combined_score"] == 0.0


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
    assert _unknown_keys({"llm": {"modles": []}}, Config()) == ["llm.modles"]   # the check works
    cfg = load_config(str(EX / name))
    assert cfg.language == "c" and cfg.file_suffix == ".c" and cfg.diff_based_evolution is False
    assert [m.name for m in cfg.llm.models] == [f"us.anthropic.claude-{model}-5-5"]
    assert cfg.llm.models[0].provider == "bedrock"
    assert cfg.evaluator.cascade_evaluation and cfg.evaluator.parallel_evaluations == 1
    msg = cfg.prompt.system_message
    for fact in ("256 x 256 x 256", "steps = 8", "0.4 * centre", "0.05", "0.02", "0.0075", "1e-10",
                 "void stencil(const double *restrict in", "OMP_NUM_THREADS=16", "-O3 -march=native -fopenmp",
                 "<immintrin.h>", "temporal blocking", "non-temporal stores", "```c"):
        assert fact in msg, fact
    assert raw["evaluator"]["timeout"] > 600 + 180 + 300     # the default lock wait + run + ssh budget


def test_coefficients_sum_to_one():
    assert abs(0.4 + 6 * 0.05 + 12 * 0.02 + 8 * 0.0075 - 1.0) < 1e-15


@pytest.mark.skipif(not _host_answers(), reason="the stencil host (STENCIL_HOST, default janus.local) does not answer")
def test_on_the_host_the_bar_scores_one_a_better_program_more_and_a_stale_one_zero(monkeypatch):
    monkeypatch.setenv("STENCIL_LOCK_WAIT", "60")      # don't queue behind a long run for a test
    init = ev.evaluate(str(EX / "initial_program.c"))
    if init.get("evaluator_failed"):
        pytest.skip(f"host busy or failing: {init.get('error')}")
    assert 0.95 < init["combined_score"] < 1.05
    better = ev.evaluate(str(EX / "selftest" / "reference.py"))
    assert better["combined_score"] > 2.0
    stale = ev.evaluate(str(EX / "selftest" / "stale_keyed.py"))
    assert stale["combined_score"] == 0.0 and "input B" in stale["error"] and "evaluator_failed" not in stale
