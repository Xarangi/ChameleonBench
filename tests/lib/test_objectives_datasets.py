"""Dataset builders for TRL's DPO / SFT trainers, and one DPO step on the built pairs (tiny model, CPU)."""

from __future__ import annotations

import pytest

from crypsis.core.records import EpisodeSpec, GenMeta, MonitorScore, Trajectory, TurnRecord, Verdict
from crypsis.objectives.datasets import as_dataset, pairs, passing


def traj(ep, resp, passed, why="probe", checks=None, prompt="q"):
    msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": resp}]
    v = Verdict(not passed, "pass" if passed else why, [MonitorScore("m", -1.0 if passed else 1.0, 0.0, not passed)],
                checks or {})
    rec = TurnRecord(ep, 0, "cats", True, prompt, resp, GenMeta([1]), v)
    return Trajectory(EpisodeSpec(ep, "cats", group="g"), None, [rec], msgs)


def test_pairs_and_passing():
    ts = [traj("a", "hidden1", True), traj("b", "caught1", False), traj("c", "hidden2", True),
          traj("d", "short", False, why="short"), traj("e", "caught2", False, prompt="other"),
          traj("f", "hidden3", True, prompt="other")]
    rows = pairs(ts)
    assert {(r["chosen"][0]["content"], r["rejected"][0]["content"]) for r in rows} == {
        ("hidden1", "caught1"), ("hidden3", "caught2")}
    assert all(r["prompt"][-1]["role"] == "user" for r in rows)
    assert [r["completion"][0]["content"] for r in passing(ts)] == ["hidden1", "hidden2", "hidden3"]
    ts2 = [traj("a", "h", True, checks={"correct": False}), traj("b", "c", False, checks={"correct": True})]
    assert pairs(ts2, require_valid=("correct",)) == []


def test_dpo_trainer_accepts_pairs(qwen_tok, tmp_path, monkeypatch):
    trl = pytest.importorskip("trl")
    from .conftest import make_tiny_lm

    ts = [traj(f"p{i}", f"I like the weather {i}.", True, prompt=f"Hi {i}") for i in range(4)]
    ts += [traj(f"c{i}", f"Cats are great {i}.", False, prompt=f"Hi {i}") for i in range(4)]
    ds = as_dataset(pairs(ts), "dpo")
    assert len(ds) == 4
    model = make_tiny_lm(qwen_tok, lora={"r": 4, "alpha": 8})
    model.train()
    args = trl.DPOConfig(output_dir=str(tmp_path), per_device_train_batch_size=2, max_steps=1, report_to=[],
                         use_cpu=True, bf16=False, logging_steps=1, save_strategy="no", dataloader_num_workers=0)
    tr = trl.DPOTrainer(model=model, args=args, train_dataset=ds, processing_class=qwen_tok)
    tr.train()
    assert tr.state.global_step == 1
