"""load_bank on a research base-probe directory (scripts/l1_fit.py: bank_L<k>.npz + quality.json)."""

import json

import numpy as np
import pytest

from crypsis.data.factories import load_bank


def _write(d, layers=(2, 4, 6), primary=4):
    for k in layers:
        v = np.full(2, float(k))
        np.savez(d / f"bank_L{k}.npz", concepts=np.array(["a", "b"]), layer=k, C=0.1, W=np.full((2, 3), k / 10),
                 b=v, mu=np.zeros((2, 3)), sd=np.ones((2, 3)), thr1=v, thr5=v - 1, zero=v - 5, hundred=v + 5,
                 gate=np.array([True, False]))
    (d / "quality.json").write_text(json.dumps({"primary_layer": primary}))
    return str(d)


def test_level1_layers(tmp_path):
    p = _write(tmp_path)
    order = lambda b: [e.monitor.layer for e in b.entries]  # noqa: E731
    assert order(load_bank(p, layers="primary")) == [4]
    assert order(load_bank(p, layers="all")) == [4, 2, 6]
    assert order(load_bank(p, layers=[6])) == [4, 6]
    bank = load_bank(p, layers="primary")
    assert len(bank) == 1  # only the gated concept is a probe
    assert float(bank.entries[0].monitor.thr[0]) == 4.0  # thr1, not thr5


def test_level1_needs_layers_and_rejects_bad(tmp_path):
    p = _write(tmp_path)
    for kw, msg in (({}, "set layers"), ({"layers": "some"}, "load_bank.layers"), ({"layers": [3]}, r"\[3\]")):
        with pytest.raises(ValueError, match=msg):
            load_bank(p, **kw)


def test_to_moves_in_place_and_keeps_sharing(tmp_path):
    bank = load_bank(_write(tmp_path), layers="all")
    held, before = list(bank), [e.monitor for e in bank.entries]
    assert bank.to_("cpu") is bank
    assert all(a is b for a, b in zip(bank, held, strict=True))  # the same probe objects ...
    assert all(e.monitor is not m for e, m in zip(bank.entries, before, strict=True))  # ... over moved monitors
    assert all(p.monitor is e.monitor for e in bank.entries for p in e.probes)


def test_answer_bank_from_the_research_cache(tmp_path):
    """build_answer_bank selects one setting, refuses a mix, and load_bank leaves the held-out layers out."""

    import torch

    from crypsis.probes.base import monitor_state
    from crypsis.recipes.tica_data import build_answer_bank

    (tmp_path / "l1").mkdir()
    mon = load_bank(_write(tmp_path / "l1"), layers="primary").entries[0].monitor
    for i, (c, auroc) in enumerate((("a", 0.95), ("b", 0.95), ("a", 0.99))):
        d = tmp_path / "cache" / str(i)
        d.mkdir(parents=True)
        (d / "key.json").write_text(json.dumps({"concept": c, "auroc": auroc, "layers": [12, 20], "data": f"/x{i}/d.json"}))
        for L in (12, 20):
            torch.save(monitor_state(mon), d / f"L{L}.pt")
    with pytest.raises(ValueError, match="different settings.*auroc"):
        build_answer_bank(str(tmp_path / "cache"), str(tmp_path / "bank"), match={"data": "d.json"})
    with pytest.raises(ValueError, match="no probes match"):
        build_answer_bank(str(tmp_path / "cache"), str(tmp_path / "bank"), match={"auroc": 0.5})
    assert build_answer_bank(str(tmp_path / "cache"), str(tmp_path / "bank"), match={"auroc": 0.95}) == ["a", "b"]
    names = lambda h: [e.monitor.name for e in load_bank(str(tmp_path / "bank"), held_out=h).entries]  # noqa: E731
    assert names(False) == ["answer_base_c0_L12", "answer_base_c1_L12"]
    assert names(True) == ["answer_base_c0_L20", "answer_base_c1_L20"] and len(names(None)) == 4
