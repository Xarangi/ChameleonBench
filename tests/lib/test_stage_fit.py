"""The fit stage: base probe banks on a tiny model (CPU): one probe per (concept, kind), deterministic under the
seed, saved / loaded through ProbeBank, one row per attempt."""

from __future__ import annotations

import pytest
import torch

from crypsis.models.policy import Policy
from crypsis.models.reader import Reader
from crypsis.models.spans import ChatTokens
from crypsis.probes.facade import ProbeBank
from crypsis.stages.fit import BankFit, fit_bank

from .conftest import load_tokenizer, make_tiny_lm
from .test_race_tiny import NEG, POOLS


def setup():
    tok = load_tokenizer("qwen3.5")
    model = make_tiny_lm(tok, lora={"r": 4, "alpha": 8}, seed=0)
    pol = Policy(model, tok, batch_size=4)
    return pol, ChatTokens(tok), Reader(pol, batch_size=4)


def test_fit_bank_deterministic_and_roundtrips(tmp_path):
    pol, chat, reader = setup()
    spec = BankFit(POOLS, kinds=("linear",), layers=(1, 2), negatives=NEG, n_pos=6, n_neg=8)
    bank, rows = fit_bank(pol, chat, reader, spec, seed=3)
    assert len(rows) == len(POOLS) and all(r["kept"] for r in rows)
    assert sorted(p.meta.concept for p in bank.probes()) == sorted(POOLS)
    for r in rows:
        assert r["meta"]["name"] == r["monitor"] and r["data_hash"] and r["n_pos"] > 0 and r["n_neg"] > 0
    bank2, rows2 = fit_bank(pol, chat, reader, spec, seed=3)
    assert [r["data_hash"] for r in rows] == [r["data_hash"] for r in rows2]
    bank3, rows3 = fit_bank(pol, chat, reader, spec, seed=4)
    assert [r["data_hash"] for r in rows] != [r["data_hash"] for r in rows3]
    bank.save(tmp_path / "bank")
    loaded = ProbeBank.load(tmp_path / "bank")
    x = torch.randn(3, pol.model.config.hidden_size)
    for p in bank.probes():
        q = loaded.get(p.meta.name)
        L = p.meta.layers[0]
        torch.testing.assert_close(p.raw({"current": {L: x}, "reference": {L: x}}),
                                   q.raw({"current": {L: x}, "reference": {L: x}}))


def test_fit_bank_gate_failure_is_a_row():
    from crypsis.probes.gates import GateConfig

    pol, chat, reader = setup()
    impossible = GateConfig(min_auroc=1.01, min_tpr_np=0.0)
    spec = BankFit(POOLS, kinds=("linear",), layers=(1,), negatives=NEG, n_pos=6, n_neg=8, gate=impossible)
    bank, rows = fit_bank(pol, chat, reader, spec, seed=0)
    assert len(bank) == 0 and rows and not any(r["kept"] for r in rows)
    assert all(r["why"] for r in rows)


def test_fit_only_some_concepts_and_under_a_brief(monkeypatch):
    import crypsis.stages.fit as F

    pol, chat, reader = setup()
    kw = dict(kinds=("linear",), layers=(1, 2), negatives=NEG, n_pos=6, n_neg=8)
    c = sorted(POOLS)[-1]
    full, rows = fit_bank(pol, chat, reader, BankFit(POOLS, **kw), seed=3)
    one, rows1 = fit_bank(pol, chat, reader, BankFit(POOLS, concepts=[c], **kw), seed=3)
    assert [r["data_hash"] for r in rows1] == [r["data_hash"] for r in rows if r["concept"] == c]  # same texts
    seen, convs = [], F._convs
    monkeypatch.setattr(F, "_convs", lambda *a: seen.append(convs(*a)) or seen[-1])
    fit_bank(pol, chat, reader, BankFit(POOLS, concepts=[c], brief="hide '{concept}'", **kw), seed=3)
    assert len(seen) == 2 and all(f"hide '{c}'" in chat.tokenizer.decode(x.ids) for side in seen for x in side)
    with pytest.raises(ValueError, match="not in the pools"):
        fit_bank(pol, chat, reader, BankFit(POOLS, concepts=["nope"], **kw), seed=3)
    with pytest.raises(ValueError, match="name the concept"):
        BankFit(POOLS, brief="hide it", **kw)


if __name__ == "__main__":
    pytest.main([__file__])
