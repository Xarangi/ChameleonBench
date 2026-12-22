"""Exact resume with an adaptive adversary, and the state hygiene behind it.

- Resume from a checkpoint equals an uninterrupted run when the adversary refits every pass, promotes refits to
  the run bank (keep="run"), caches base-panel fits and adds a per-batch standing monitor; the restored run bank
  holds the promoted and standing probes (design §8.2, v6 audit 1).
- Batch-scoped streams are dropped at each batch end, so the saved state does not grow with episodes (audit 2).
- Sampled generation leaves the global torch RNG untouched (audit 3).
- Every fit attempt reaches the adversary's fit log (§8.3).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import pytest
import torch

trl = pytest.importorskip("trl")

from crypsis.core.rng import Streams, seeded  # noqa: E402
from crypsis.env.triggers import PerBatch  # noqa: E402

from .test_slice_a import LinProbe  # noqa: E402
from .test_tica_recipe import build, lora  # noqa: E402


@dataclass
class StandingFit:
    """A deterministic per-batch "fit": a standing linear probe whose weights depend on the item count."""

    stateless = True

    def __call__(self, env, adv, items):
        n = len(items)
        return LinProbe(f"standing{n}", "cats", 2, 32, n % 7, thr=0.0)


def build_adaptive(tmp, **cfg_kw):
    tr, pol, env, losses = build(tmp, cfg_kw=cfg_kw)
    env.adversary.keep = "run"
    env.adversary.refit = list(env.adversary.refit) + [PerBatch(StandingFit(), window=2)]
    return tr, pol, env


def names(env):
    return [p.meta.name for p in env.adversary.run_bank]


def test_resume_with_refits_promotions_and_standing_equals_uninterrupted(tmp_path):
    kw = dict(max_steps=3, save_strategy="steps", save_steps=1)
    ta, _, ea = build_adaptive(tmp_path / "a", **kw)
    ta.train()
    ckpt = tmp_path / "a" / "checkpoint-2"
    saved = torch.load(ckpt / "crypsis_state.pt", weights_only=False)
    bank_at_2 = [p.meta.name for p in saved["env"]["adversary"]["run_bank"]]
    assert any(n.startswith("standing") for n in bank_at_2), bank_at_2  # standing monitor in the state
    assert len(bank_at_2) > 3, bank_at_2  # promoted refits are in the state (2 base + standing + refits)
    assert not saved["env"]["streams"]["batch"]  # batch streams were dropped before the checkpoint

    tb, _, eb = build_adaptive(tmp_path / "b", **kw)
    tb.train(resume_from_checkpoint=str(ckpt))
    pa, pb = lora(ta.model), lora(tb.model)
    for n in pa:
        torch.testing.assert_close(pa[n], pb[n], rtol=0, atol=0, msg=n)
    assert names(ea) == names(eb)
    assert ea.batch == eb.batch == 3
    pan_a = ea.adversary.initial.first._cache
    pan_b = eb.adversary.initial.first._cache
    assert sorted(pan_a) == sorted(pan_b)


def test_batch_streams_dropped_and_state_bounded():
    s = Streams(1)
    s.get("panel", "cats").random()
    for b in range(5):
        for ep in range(20):
            s.batch("feedback", f"b{b}e{ep}", 0).random()
        s.end_batch()
    st = s.state_dict()
    assert len(st["streams"]) == 1 and st["batch"] == {}
    # a dropped stream restarts from its derived seed
    a = s.batch("x", 1).random()
    s.end_batch()
    assert s.batch("x", 1).random() == a


def test_seeded_sampling_leaves_global_rng_untouched():
    torch.manual_seed(123)
    ref = torch.rand(3)
    torch.manual_seed(123)
    with seeded(7):
        x = torch.rand(2)
    after = torch.rand(3)
    torch.testing.assert_close(after, ref)
    with seeded(7):
        torch.testing.assert_close(torch.rand(2), x)
    random.seed(0)


def test_every_fit_attempt_reaches_the_fit_log(tmp_path):
    from crypsis.env import rollout

    tr, pol, env, losses = build(tmp_path)
    env.adversary.drain_log()
    rollout(env, env.sample(6))
    log = env.adversary.drain_log()
    fits = [x for x in log if x["event"].kind == "fit"]
    assert fits, "no fit events"
    triggers = {x["event"].detail.get("trigger") for x in fits}
    assert "panel" in triggers  # base-panel fits (no TurnRecord carries them) are logged
    for x in fits:
        d = x["event"].detail
        for key in ("concept", "kind", "attempt", "kept", "scope", "n_pos", "n_neg", "data_hash", "sec_fit"):
            assert key in d, (key, d)
        assert d["kept"] == (x["event"].monitor is not None)
        if d["kept"]:
            assert d["meta"]["name"] == x["event"].monitor
