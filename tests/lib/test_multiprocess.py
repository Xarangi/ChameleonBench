"""What several processes must agree on or keep apart (found by the 2026-12-22 audit): whole runs in two CPU
processes, and the merge rules on their own."""

from __future__ import annotations

import json
import pickle
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("trl")

from transformers import TrainerCallback  # noqa: E402

from crypsis.runs import open_run  # noqa: E402
from tests.lib.test_env_core import FakeProbe  # noqa: E402
from tests.lib.test_stages import _env, lora, runs, site, train_cfg, write  # noqa: E402, F401 - fixtures
from tests.lib.test_stop import launch  # noqa: E402

cpu_only = pytest.mark.skipif(torch.cuda.is_available(), reason="gloo on the CPU")


class Boom(TrainerCallback):
    """Process 1 fails while step 2 begins."""

    def on_step_begin(self, args, state, control, **kw):
        import os

        if state.global_step == 1 and int(os.environ.get("RANK", 0)) == 1:
            raise RuntimeError("boom on rank 1")


@cpu_only
def test_promoted_probes_records_and_resume(site, runs, tmp_path):  # noqa: F811
    def start(name, steps):
        cfg = train_cfg(site, runs["fit"] / "banks" / "base", max_steps=steps)
        cfg["env"]["adversary"].update(keep="run", refit=[{"type": "OnCatch"}])
        (tmp_path / name).mkdir()
        launch(str(write(tmp_path / f"{name}.yaml", cfg)), "--root", str(tmp_path / name))
        return next((tmp_path / name).iterdir())

    whole, cut = start("whole", 3), start("cut", 2)
    ck = whole / "checkpoints" / "checkpoint-3"
    banks = [[p.meta.name for p in torch.load(ck / f, weights_only=False)["env"]["adversary"]["run_bank"]]
             for f in ("crypsis_state.pt", "crypsis_state.r1.pt")]
    assert banks[0] == banks[1] and len(banks[0]) > 3  # the refits of both processes joined both banks
    weights = open_run(whole).probe_weights()  # both processes fit the base panel under the same names
    assert any(k.startswith("panel:") for k in weights)

    with pytest.raises(AssertionError):  # refused on one process, and the refusal changes nothing
        launch_one(cut, "trainer.args.max_steps=4")
    assert open_run(cut).config["trainer"]["args"]["max_steps"] == 2
    launch("--resume", str(cut), "trainer.args.max_steps=3")
    a, b = lora(ck), lora(cut / "checkpoints" / "checkpoint-3")
    assert all(torch.equal(a[n], b[n]) for n in a)


def launch_one(run, *overrides):
    from crypsis.cli import main
    from crypsis.runs import RecipeChanged

    try:
        main(["run", "--resume", str(run), *overrides])
    except RecipeChanged as e:
        assert "world size" in str(e)
        raise AssertionError from e


@cpu_only
def test_a_failure_on_another_process_is_kept(site, runs, tmp_path):  # noqa: F811
    from crypsis.runs.commands import show

    cfg = train_cfg(site, runs["fit"] / "banks" / "base")
    cfg["objective"]["callbacks"] = [{"type": "tests.lib.test_multiprocess.Boom"}]
    launch(str(write(tmp_path / "c.yaml", cfg)), "--root", str(tmp_path / "runs"), ok=False)
    d = next((tmp_path / "runs").iterdir())
    assert "boom on rank 1" in (d / "fail.s0.r1.txt").read_text() and "boom on rank 1" in show(d)


def test_rates_are_pooled_over_processes(monkeypatch):
    import accelerate.utils as U

    from crypsis.trainers.metrics import Ratio, reduce

    ranks = [{"env/pass_rate": Ratio(1, 1), "env/judged_n": 1.0, "sys/mem_train_gb": 3.0, "x": 1.0},
             {"env/pass_rate": Ratio(0, 3), "env/judged_n": 3.0, "sys/mem_train_gb": 5.0}]
    ranks = pickle.loads(pickle.dumps(ranks))
    monkeypatch.setattr(U, "gather_object", lambda x: ranks)
    out = reduce(SimpleNamespace(accelerator=SimpleNamespace(num_processes=2)), ranks[0])
    assert out == {"env/pass_rate": 0.25, "env/judged_n": 4.0, "sys/mem_train_gb": 5.0, "x": 1.0}


def test_batch_fits_come_from_the_first_process():
    from crypsis.env.adversary import Adversary
    from crypsis.env.triggers import PerBatch

    adv = Adversary(run_bank=[FakeProbe("base", 0.0)])
    trig = PerBatch(fit=lambda env, adv, items: [FakeProbe("mine", 1.0)], window=1)
    first = [FakeProbe("first", 2.0)]
    calls = []

    def gather(x):
        calls.append(x)
        return [x, []] if len(calls) == 1 else [first, x]

    env = SimpleNamespace(world_size=2, rank=1, gather=gather, reader=None, batch=0)
    trig._batch = [{"ep": "e", "t": 0}]
    trig.on_batch_end(env, adv)
    assert [p.meta.name for p in adv.run_bank] == ["base", "first@b0"]


def test_a_checkpoint_without_its_world_file_is_partial(tmp_path):
    from crypsis.stages.checkpoints import newest_complete

    for step in (1, 2):
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        for f in ("trainer_state.json", "crypsis_state.pt", "crypsis_state.r1.pt"):
            (d / f).write_text("{}")
    (tmp_path / "checkpoint-1" / "crypsis_world.json").write_text(json.dumps({"world_size": 2}))
    assert newest_complete(tmp_path, 2) == str(tmp_path / "checkpoint-1")


def test_a_cut_line_does_not_swallow_the_next_row(tmp_path):
    from crypsis.runs.writers import append_rows, read_jsonl_iter

    f = tmp_path / "x.jsonl"
    append_rows(f, [{"a": 1}])
    with open(f, "a") as fh:
        fh.write('{"a": 2')
    append_rows(f, [{"a": 3}])
    append_rows(f, [{"a": 4}])
    assert [r["a"] for r in read_jsonl_iter(f)] == [1, 3, 4]


def test_jsonl_in_a_run_has_a_file_per_launch_and_process(tmp_path):
    from crypsis.evals import Jsonl

    rec = Jsonl(tmp_path / "turns.jsonl")
    rec.in_run(1, 2)
    assert rec.path == tmp_path / "turns.s1.r2.jsonl"
