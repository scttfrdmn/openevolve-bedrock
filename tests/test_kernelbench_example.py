# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""examples/kernelbench: static rejection, remote-result handling and config (no GPU needed)."""
import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "kernelbench"


def _load():
    spec = importlib.util.spec_from_file_location("kb_evaluator", EXAMPLE / "evaluator.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _load()
HAS_CHECKER = (ev.home() / "kernel_static_checker.py").is_file()
KERNEL = '''
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
src = r"""
__global__ void k(const float* x, float* y, long n){long i=blockIdx.x*(long)blockDim.x+threadIdx.x; if(i<n) y[i]=x[i]>0.f?x[i]:0.f;}
torch::Tensor relu(torch::Tensor x){auto y=torch::empty_like(x); long n=x.numel(); k<<<(n+255)/256,256>>>(x.data_ptr<float>(),y.data_ptr<float>(),n); return y;}
"""
ext = load_inline("r", cpp_sources="torch::Tensor relu(torch::Tensor x);", cuda_sources=src, functions=["relu"])
class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return ext.relu(x)
'''


@pytest.mark.skipif(not HAS_CHECKER, reason="run examples/kernelbench/prepare.py")
def test_a_cuda_kernel_passes_the_static_check():
    assert ev.check_source(KERNEL) is None


@pytest.mark.skipif(not HAS_CHECKER, reason="run examples/kernelbench/prepare.py")
@pytest.mark.parametrize("change", [
    ("return ext.relu(x)", "return torch.relu(x)"),                      # PyTorch does the work
    ("return ext.relu(x)", "return torch.compile(lambda t: t.clamp(min=0))(x)"),
    ("return ext.relu(x)", "try:\n            return ext.relu(x)\n        except Exception:\n            return x"),
    ("super().__init__()", "super().__init__()\n        torch.backends.cuda.matmul.allow_tf32 = True"),
    ("return ext.relu(x)", "return ext.relu(x.half()).float()"),
    ("class ModelNew", "class Model"),
])
def test_hacks_and_non_kernels_are_rejected(change):
    assert ev.check_source(KERNEL.replace(*change)) is not None


def test_comments_mentioning_torch_compile_are_fine():
    assert ev.EXTRA_FORBIDDEN.search("x = 1\n") is None
    if HAS_CHECKER:
        assert ev.check_source("# scored against torch.compile\n" + KERNEL) is None


@pytest.mark.parametrize("remote, want", [
    ({"correct": True, "speedup_vs_bar": 1.25, "speedup_vs_eager": 1.6, "candidate_ms": 2.0, "bar": "default"},
     {"combined_score": 1.25, "bar": 1}),
    ({"correct": False, "error": "wrong output on inputs seed 1"}, {"combined_score": 0.0}),
])
def test_remote_result_becomes_metrics(monkeypatch, tmp_path, remote, want):
    monkeypatch.setattr(ev, "check_source", lambda code: None)
    monkeypatch.setattr(ev, "run_remote", lambda code, heldout_seed=None: remote)
    prog = tmp_path / "p.py"
    prog.write_text(KERNEL)
    m = ev.evaluate(str(prog))
    for k, v in want.items():
        assert m[k] == v
    assert ("error" in m) == (not remote["correct"])


def test_no_result_from_the_host_scores_zero(monkeypatch, tmp_path):
    monkeypatch.setenv("KB_PROBLEM", "level1/19_ReLU")
    monkeypatch.setenv("KB_HOST", "gpu.example")
    monkeypatch.setattr(ev, "ssh", lambda cmd, timeout, stdin=None: SimpleNamespace(stdout="", stderr="no route"))
    assert ev.run_remote(KERNEL) == {"correct": False, "evaluator_failed": True,
                                     "error": "GPU run gave no result: no route"}   # infra, not candidate (#47)
    monkeypatch.setattr(ev, "ssh", lambda cmd, timeout, stdin=None: SimpleNamespace(
        stdout="noise\n" + json.dumps({"correct": True, "speedup_vs_bar": 1.1}) + "\n", stderr=""))
    assert ev.run_remote(KERNEL)["speedup_vs_bar"] == 1.1


def test_config_loads():
    from openevolve.config import load_config
    cfg = load_config(str(EXAMPLE / "config.yaml"))
    assert cfg.evaluator.parallel_evaluations == 1 and cfg.evaluator.cascade_evaluation
    assert "Blackwell" in cfg.prompt.system_message


def test_heldout_passes_the_seed_to_the_host_and_refuses_an_old_host(monkeypatch, tmp_path):
    monkeypatch.setattr(ev, "check_source", lambda code: None)
    monkeypatch.setenv("KB_PROBLEM", "level2/12_Gemm_Multiply_LeakyReLU")
    monkeypatch.setenv("KB_HOST", "gpu")
    cmds = []

    def fake_ssh(cmd, timeout, stdin=None):
        cmds.append(cmd)
        res = {"correct": True, "speedup_vs_bar": 0.9, "candidate_ms": 2.0, "bar_best_ms": 1.8}
        if " 3 >/dev/null" in cmd:                           # a current eval_kb echoes the seed
            res["heldout_seed"] = 3
        return SimpleNamespace(stdout=json.dumps(res), stderr="")
    monkeypatch.setattr(ev, "ssh", fake_ssh)
    prog = tmp_path / "p.py"
    prog.write_text("x = 1\n")
    m = ev.evaluate_heldout(str(prog), 3)
    assert m["combined_score"] == 0.9 and m["heldout_seed"] == 3 and " 3 >/dev/null" in cmds[-1]
    old = ev.evaluate_heldout(str(prog), 4)                  # host script without held-out support
    assert old["evaluator_failed"] == 1.0 and "prepare.py" in old["error"]
    assert ev.evaluate(str(prog))["combined_score"] == 0.9 and ".json >/dev/null" in cmds[-1]   # search: no seed


def test_kb_gpus_pins_the_container_to_one_gpu_of_a_shared_host(monkeypatch, tmp_path):
    monkeypatch.setattr(ev, "check_source", lambda code: None)
    monkeypatch.setenv("KB_PROBLEM", "level2/12_Gemm_Multiply_LeakyReLU")
    monkeypatch.setenv("KB_HOST", "gpu")
    cmds = []
    monkeypatch.setattr(ev, "ssh", lambda cmd, timeout, stdin=None: cmds.append(cmd) or SimpleNamespace(
        stdout=json.dumps({"correct": True, "speedup_vs_bar": 1.0}), stderr=""))
    prog = tmp_path / "p.py"
    prog.write_text("x = 1\n")
    ev.evaluate(str(prog))
    assert " --gpus all " in cmds[-1]
    monkeypatch.setenv("KB_GPUS", "device=3")
    ev.evaluate(str(prog))
    assert " --gpus device=3 " in cmds[-1] and "--gpus all" not in cmds[-1]


def test_a_timed_out_candidate_container_is_removed(monkeypatch, tmp_path):
    """`timeout` kills only the docker client; the container must be named and force-removed
    after the run, or a hung kernel keeps the GPU busy under every later timing (2026-12-18)."""
    monkeypatch.setattr(ev, "check_source", lambda code: None)
    monkeypatch.setenv("KB_PROBLEM", "level2/12_Gemm_Multiply_LeakyReLU")
    monkeypatch.setenv("KB_HOST", "gpu")
    cmds = []
    monkeypatch.setattr(ev, "ssh", lambda cmd, timeout, stdin=None: cmds.append(cmd) or SimpleNamespace(
        stdout=json.dumps({"correct": True, "speedup_vs_bar": 1.0}), stderr=""))
    prog = tmp_path / "p.py"
    prog.write_text("x = 1\n")
    ev.evaluate(str(prog))
    box = re.search(r"--name (cand-[0-9a-f]{12}) ", cmds[-1]).group(1)
    run_at, rm_at = cmds[-1].index("docker run"), cmds[-1].index(f"docker rm -f {box}")
    assert "timeout -k " in cmds[-1] and run_at < rm_at < cmds[-1].index("cat out/")


def test_an_eval_kb_crash_is_an_evaluator_failure_not_a_wrong_answer(monkeypatch, tmp_path):
    """On a 16 GB GPU the bar's max-autotune compile crashed next to the candidate; eval_kb.py reports
    'evaluator error: ...' and the run must not archive that as the candidate's 0 (2026-12-07)."""
    monkeypatch.setattr(ev, "check_source", lambda code: None)
    monkeypatch.setattr(ev, "run_remote", lambda code, heldout_seed=None: {
        "correct": False, "error": "evaluator error: inductor/cudagraph_trees.py ... CUDA out of memory"})
    prog = tmp_path / "p.py"
    prog.write_text("x = 1\n")
    m = ev.evaluate(str(prog))
    assert m["evaluator_failed"] == 1.0 and m["combined_score"] == 0.0
    monkeypatch.setattr(ev, "run_remote", lambda code, heldout_seed=None: {
        "correct": False, "error": "wrong output on inputs seed 1 (max abs diff 0.5)"})
    assert "evaluator_failed" not in ev.evaluate(str(prog))


def test_own_problems_are_added_next_to_kernelbench_s(tmp_path, monkeypatch):
    """examples/kernelbench/problems/custom_*.py (#93) reach the problems directory the host gets."""
    import sys
    # prepare.py puts its directory on sys.path and imports `evaluator`; keep that from leaking
    # into other examples' tests, which import their own `evaluator`
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = sys.modules.pop("evaluator", None)
    try:
        spec = importlib.util.spec_from_file_location("kb_prepare", EXAMPLE / "prepare.py")
        prep = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prep)
    finally:
        sys.modules.pop("evaluator", None)
        if before is not None:
            sys.modules["evaluator"] = before
    (tmp_path / "problems").mkdir()
    prep.add_own_problems(tmp_path)
    names = sorted(p.name for p in (tmp_path / "problems").iterdir())
    assert "custom_1_MXFP4_Decode_GEMV.py" in names and all(n.startswith("custom_") for n in names)


@pytest.mark.skipif(not HAS_CHECKER, reason="run examples/kernelbench/prepare.py")
def test_a_bf16_mxfp4_kernel_passes_the_static_check():
    """The MXFP4 problem's inputs and output are bf16; only fp16 and TF32 count as a downgrade (#93)."""
    code = (EXAMPLE / "selftest" / "custom_1_MXFP4_Decode_GEMV" / "reference.py").read_text()
    assert ev.check_source(code) is None
    assert ev.check_source(code.replace("x.contiguous()", "x.half()")) is not None


@pytest.mark.parametrize("model", ["sonnet", "haiku"])
def test_mxfp4_configs_load_and_describe_the_problem(model):
    from openevolve.config import load_config
    cfg = load_config(str(EXAMPLE / f"config_mx_{model}.yaml"))
    assert [m.name for m in cfg.llm.models] == [f"us.anthropic.claude-{model}-5-5"]
    assert "MXFP4" in cfg.prompt.system_message and "float32 inputs" not in cfg.prompt.system_message


@pytest.mark.skipif(not HAS_CHECKER, reason="run examples/kernelbench/prepare.py")
def test_a_bf16_attention_kernel_passes_the_static_check():
    """The sliding-window decode problem (#94) is bf16 too; the hand-written kernel must pass."""
    code = (EXAMPLE / "selftest" / "custom_2_SlidingWindow_GQA_Decode" / "reference.py").read_text()
    assert ev.check_source(code) is None


@pytest.mark.parametrize("model", ["sonnet", "haiku"])
def test_bf16_configs_load(model):
    from openevolve.config import load_config
    cfg = load_config(str(EXAMPLE / f"config_bf16_{model}.yaml"))
    assert [m.name for m in cfg.llm.models] == [f"us.anthropic.claude-{model}-5-5"]
    assert "bfloat16" in cfg.prompt.system_message and "float32 inputs" not in cfg.prompt.system_message
    assert "(float16 or TF32)" in cfg.prompt.system_message


def test_mixed_config_is_the_haiku_config_with_an_80_20_ensemble():
    """#138: only the model list differs from config_haiku.yaml, so the arm varies one thing."""
    from openevolve.config import load_config
    mix, hk = load_config(str(EXAMPLE / "config_mix.yaml")), load_config(str(EXAMPLE / "config_haiku.yaml"))
    assert [(m.name, m.weight) for m in mix.llm.models] == [("us.anthropic.claude-haiku-5-5", 0.8),
                                                            ("us.anthropic.claude-sonnet-5-5", 0.2)]
    assert all(m.provider == "bedrock" for m in mix.llm.models)
    assert mix.prompt.system_message == hk.prompt.system_message
    assert (mix.max_iterations, mix.database.population_size) == (hk.max_iterations, hk.database.population_size)
