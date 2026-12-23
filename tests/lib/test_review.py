"""Regressions found by reviewing the audit fixes (2026-12-22)."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

pytest.importorskip("trl")
import torch  # noqa: E402

from crypsis.cli import main  # noqa: E402
from crypsis.config import user_modules  # noqa: E402
from crypsis.core.records import GenMeta  # noqa: E402
from crypsis.env import BaseBank, Budget, rollout  # noqa: E402
from crypsis.objectives.terms import nobrief_conv  # noqa: E402
from crypsis.runs import open_run  # noqa: E402

from .test_silent_errors import policy, tiny_env  # noqa: E402
from .test_stages import _env, runs, site, train_cfg, write  # noqa: E402, F401 - fixtures


@pytest.mark.parametrize("budget", [None, Budget(1, 2, 2)])
def test_nobrief_reference_asks_what_was_asked_after_a_switch(budget):
    """A turn-budget switch rewrites the episode's later texts; the reference must follow it."""

    p = policy()
    env = tiny_env(p, BaseBank(k=1), [], turns=8, force=False, switch_prob=1.0, max_switches=1, thr=-1e6, budget=budget)
    ids = p.tokenizer("hello there", add_special_tokens=False)["input_ids"]
    trajs = rollout(env, env.sample(4), lambda ps, seeds: [(GenMeta(list(ids), None, 0, 0, True, False), "hello there")
                                                          for _ in ps])
    assert any(len({r.concept for r in tr.turns}) > 1 for tr in trajs), "no episode switched"
    if budget:
        assert any(r.text != tr.spec.fields["texts"][r.t] for tr in trajs for r in tr.turns), "no text was rewritten"
    tok = env.chat.tokenizer
    for tr in trajs:
        ref = nobrief_conv(env, tr)
        asked = [tok.decode(ref.ids[s.start:s.end]) for s in ref.segments if s.role in ("user", "feedback")]
        for r, u in zip(tr.turns, asked, strict=True):
            assert r.request.split("\n\n")[-1].strip()[-25:] in u, (r.t, r.request, u)


def test_a_users_probe_kind_is_recorded():
    got = user_modules({"probes": {"b": {"type": "BankFit", "kinds": ["linear", "tests.lib.own_kind.Mine"]}}})
    assert list(got) == ["tests.lib.own_kind"]


def test_resume_of_a_run_with_adapter_off_probes_is_refused(site, runs, tmp_path):  # noqa: F811
    cfg = train_cfg(site, runs["fit"] / "banks" / "base", max_steps=1)
    main(["run", str(write(tmp_path / "c.yaml", cfg)), "--root", str(tmp_path / "runs")])
    (d,) = (tmp_path / "runs").iterdir()
    f = max((d / "checkpoints").glob("checkpoint-*")) / "crypsis_state.pt"
    st = torch.load(f, weights_only=False)
    for p in st["env"]["adversary"]["run_bank"]:  # what a run started before the fix saved
        p.meta = replace(p.meta, views=("reference",))
    torch.save(st, f)
    with pytest.raises(ValueError, match="without its adapter"):
        main(["run", "--resume", str(d), "trainer.args.max_steps=2"])


def test_a_resumed_eval_runs_only_unfinished_races(site, runs, tmp_path):  # noqa: F811
    cfg = train_cfg(site, runs["fit"] / "banks" / "base")
    cfg["data"]["n_turns"] = 3  # a plain value, used once: it must not make the resumed config look changed
    cfg["env"]["scenario"]["turns"] = "${data.n_turns}"
    race = {"episodes": 2, "seeds": [0], "batch": 2, "max_new": 4, "checkpoints": [f"{runs['train']}@2"]}
    cfg.update(run={"kind": "eval", "name": "ev", "seed": 1}, eval={"races": {"a": race, "b": race}})
    main(["run", str(write(tmp_path / "e.yaml", cfg)), "--root", str(tmp_path / "runs")])
    (d,) = (tmp_path / "runs").iterdir()
    done, cut = sorted((d / "evals").iterdir())
    before = (done / "summary.json").stat().st_mtime_ns
    (cut / "summary.json").unlink()  # as if stopped during the second race
    main(["run", "--resume", str(d)])
    assert (done / "summary.json").stat().st_mtime_ns == before
    assert json.loads((cut / "summary.json").read_text())["episodes"] == 2
    assert open_run(d).manifest["status"] == "done"


def test_every_backend_keeps_batch_windows_out_of_checkpoints():
    from types import SimpleNamespace as NS

    from crypsis.env.triggers import PerBatch
    from crypsis.stages import races

    trig = PerBatch.__new__(PerBatch)
    env = NS(bind=lambda **k: None, adversary=NS(refit=[trig], fitters=lambda: []))
    mp = pytest.MonkeyPatch()
    mp.setattr(races, "chat_of", lambda *a: None)
    mp.setattr(races, "reader_of", lambda *a: None)
    for text, keep in (("all", True), ("none", False)):
        races.bind_env(env, NS(perf=NS(probe_cache=None), record=NS(text=text)), None)
        assert trig.save_items is keep
    mp.undo()
