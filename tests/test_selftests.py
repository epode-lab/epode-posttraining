"""The self-test scripts that live next to the code they check, run as they are meant to be run (one process each, CPU).

  odyssey/posttrain/lcreason/code/test_code.py   long-context code generators (45 checks)
  odyssey/posttrain/reasoning/test_reasoning.py  thinking rows, rewards, answer checking (unittest)
  odyssey/posttrain/engine/test_tiny.py          the post-training engines on a tiny random Epode model: gradients against autograd,
                                                 expert slices, the length-aware query factor, optimizer steps, delta round trips

Scripts that need a GPU, model weights or the Odyssey tokenizer are listed in the README under "Tests"."""
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "odyssey", "posttrain")


def run(cwd, *args, env=None, timeout=900):
    r = subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True, timeout=timeout, env={**os.environ, **(env or {})})
    return r.returncode, r.stdout + r.stderr


def test_long_context_code_generators():
    code, out = run(os.path.join(P, "lcreason", "code"), "test_code.py")
    assert code == 0 and " 0 failed" in out, out[-2000:]


def test_reasoning_pipeline():
    code, out = run(os.path.join(P, "reasoning"), "test_reasoning.py")
    assert code == 0 and "OK" in out.splitlines()[-1], out[-2000:]


def test_engines_on_a_tiny_model(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    model = tmp_path / "model"                                       # the model code with the length-aware query factor, as on the trainer
    shutil.copytree(os.path.join(P, "compat", "epode_hf"), model)
    code, out = run(P, os.path.join("longctx", "patch_logn.py"), str(model / "modeling_epode.py"))
    assert code == 0, out
    code, out = run(os.path.join(P, "engine"), "test_tiny.py", "cpu", env={"EPODE_MODEL_DIR": str(model)})
    assert code == 0 and "TEST_TINY ALL OK" in out, "\n".join(l for l in out.splitlines() if not l.startswith("OK"))[-3000:]
