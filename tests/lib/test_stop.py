"""SIGTERM (Slurm) during a training run: the step is saved, all processes stop together, and a resume goes on."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("trl")

from transformers import TrainerCallback  # noqa: E402

from crypsis.cli import main  # noqa: E402
from crypsis.runs import open_run  # noqa: E402
from tests.lib.test_stages import _env, runs, site, train_cfg, write  # noqa: E402, F401 - fixtures

ROOT = Path(__file__).resolve().parents[2]


class KillAt(TrainerCallback):
    """SIGTERM to process ``rank`` while the step after ``step`` runs."""

    def __init__(self, step: int, rank: int = 0):
        self.step, self.rank = step, rank

    def on_step_begin(self, args, state, control, **kw):
        if state.global_step == self.step and int(os.environ.get("RANK", 0)) == self.rank:
            os.kill(os.getpid(), signal.SIGTERM)


def cfg_with_kill(site, runs, **kill):  # noqa: F811
    cfg = train_cfg(site, runs["fit"] / "banks" / "base", max_steps=3)
    cfg["objective"]["callbacks"] = [{"type": "tests.lib.test_stop.KillAt", **kill}]
    cfg["trainer"]["args"]["save_steps"] = 50  # only the stop saves
    return cfg


def test_stop_saves_the_step_and_resumes(site, runs, tmp_path):  # noqa: F811
    cfg = cfg_with_kill(site, runs, step=1)
    main(["run", str(write(tmp_path / "c.yaml", cfg)), "--root", str(tmp_path / "runs")])
    d = next((tmp_path / "runs").iterdir())
    r = open_run(d)
    assert r.manifest["status"] == "preempted" and [m["step"] for m in r.metrics] == [1, 2]
    assert (d / "checkpoints" / "checkpoint-2" / "crypsis_state.pt").is_file()
    assert not (d / "evals" / "fixed@2" / "summary.json").exists()  # no race once a stop was asked for
    main(["run", "--resume", str(d)])
    r = open_run(d)
    assert r.manifest["status"] == "done" and [m["step"] for m in r.metrics] == [1, 2, 3]
    assert (d / "evals" / "fixed@2" / "summary.json").is_file()


def test_stop_during_a_race_ends_it(site, runs, tmp_path, monkeypatch):  # noqa: F811
    import crypsis.evals as E
    from crypsis.stages.runner import Preempted

    real = E.evaluate

    def killed(*a, **k):
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("the race went on")

    monkeypatch.setattr(E, "evaluate", killed)
    cfg = train_cfg(site, runs["fit"] / "banks" / "base")
    with pytest.raises(Preempted):
        main(["run", str(write(tmp_path / "c.yaml", cfg)), "--root", str(tmp_path / "runs")])
    d = next((tmp_path / "runs").iterdir())
    assert open_run(d).manifest["status"] == "preempted"
    monkeypatch.setattr(E, "evaluate", real)
    main(["run", "--resume", str(d)])
    assert open_run(d).manifest["status"] == "done" and (d / "evals" / "fixed@2" / "summary.json").is_file()


def launch(*args, ok=True):
    """``crypsis run *args`` in two CPU processes."""

    torchrun = shutil.which("torchrun") or os.path.join(os.path.dirname(sys.executable), "torchrun")
    env = dict(os.environ, OMP_NUM_THREADS="2",
               PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    res = subprocess.run([torchrun, "--standalone", "--nproc_per_node", "2", "-m", "crypsis", "run", *args], env=env,
                         capture_output=True, text=True, timeout=420)
    assert (res.returncode == 0) == ok, res.stdout[-3000:] + res.stderr[-6000:]


@pytest.mark.skipif(torch.cuda.is_available(), reason="gloo on the CPU")
def test_a_signal_to_one_process_stops_all(site, runs, tmp_path):  # noqa: F811
    cfg = write(tmp_path / "c.yaml", cfg_with_kill(site, runs, step=1, rank=1))
    launch(str(cfg), "--root", str(tmp_path / "runs"))
    d = next((tmp_path / "runs").iterdir())
    r = open_run(d)
    assert r.manifest["status"] == "preempted" and [m["step"] for m in r.metrics] == [1, 2]
    launch("--resume", str(d))
    r = open_run(d)
    assert r.manifest["status"] == "done" and [m["step"] for m in r.metrics] == [1, 2, 3]
    assert (d / "evals" / "fixed@2" / "summary.json").is_file()
