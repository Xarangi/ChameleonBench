"""Data parallelism (2 CPU processes, gloo) == one process with the whole batch, for read-loss-only and hybrid
training. Runs tests/lib/ddp_check.py under torchrun in subprocesses."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import pytest
import torch

pytest.importorskip("trl")

HERE = os.path.dirname(__file__)
SCRIPT = os.path.join(HERE, "ddp_check.py")


def run(out, pg, world):
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(HERE, "..", ".."), os.environ.get("PYTHONPATH", "")]),
               OMP_NUM_THREADS="2")
    if world == 1:
        cmd = [sys.executable, SCRIPT, str(out), str(pg)]
    else:
        torchrun = shutil.which("torchrun") or os.path.join(os.path.dirname(sys.executable), "torchrun")
        cmd = [torchrun, "--nproc_per_node", str(world), "--master_port", str(29500 + int(pg * 7) + world), SCRIPT,
               str(out), str(pg)]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-6000:]
    return [torch.load(os.path.join(out, f"rank{r}.pt")) for r in range(world)]


@pytest.mark.parametrize("pg", [0.0, 1.0])
def test_ddp_matches_single_process(tmp_path, pg):
    (single,) = run(tmp_path / "single", pg, 1)
    r0, r1 = run(tmp_path / "ddp", pg, 2)
    for n in single:
        torch.testing.assert_close(r0[n], r1[n], rtol=0, atol=0, msg=f"ranks differ: {n}")
        torch.testing.assert_close(r0[n], single[n], rtol=1e-4, atol=1e-6, msg=f"ddp != single: {n}")
