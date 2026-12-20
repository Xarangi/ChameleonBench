"""Regressions for the crypsis.probes audit fixes (12-20): copies that do not alias live monitors,
frozen probe nets, calibration that does not leak, the EvDet per-concept calibration, kind parsing,
uncalibrated scales, data digests with boundaries, evdet scale / gate reasons, RNG isolation."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from crypsis.probes import (
    PROBE_KINDS,
    GateConfig,
    KindSpec,
    calibrate_monitor,
    fit_probe,
    fit_with_info,
    kind_of,
    parse_kind,
    split_kind,
    split_version,
)
from crypsis.probes.cache import data_digest
from crypsis.probes.kinds import bank as K_bank
from crypsis.probes.kinds import evdet as K_ev
from crypsis.probes.kinds import zoo
from crypsis.probes.kinds.linear import ConceptProbeBank
from crypsis.probes.kinds.ood import fit_ood

D = 4
LENIENT = GateConfig(min_auroc=0.0, min_tpr_np=0.0, min_tpr_ic=0.0, fpr=0.1, cv_folds=2)


def _g(seed):
    return torch.Generator().manual_seed(seed)


def toks(n, shift, seed):
    g = _g(seed)
    return [torch.randn(3 + i % 3, D, generator=g) + shift for i in range(n)]


def rows(n, shift, seed):
    return torch.randn(n, D, generator=_g(seed)) + shift


def _net_monitors():
    torch.manual_seed(0)
    return [zoo.LitTokenMonitor("rlobf_max", "lit", 3, "c", zoo._TokLinear(D)),
            zoo.McKMonitor("mck_softmax", "mck", 3, "c", zoo._MckNet("mck_softmax", D)),
            zoo.TokensEnsMonitor("nc_ens8_tok", "tens", 3, "c",
                                 {2: torch.nn.Linear(D, 1), 3: torch.nn.Linear(D, 1)})]


def _params(mon):
    nets = mon.lins.values() if hasattr(mon, "lins") else [mon.net]
    return [p for n in nets for p in n.parameters()]


def _inputs(mon, x):
    return {L: x for L in mon.layers_used} if mon.layers_used else x


# 1. to() / state() copy the nets instead of moving the live ones
def test_to_and_state_do_not_alias_nets():
    for mon in _net_monitors():
        for cp in (mon.to("cpu"), mon.state()["monitor"]):
            assert not ({id(p) for p in _params(cp)} & {id(p) for p in _params(mon)})
            x = toks(3, 0.0, 1)
            before = mon.logits(_inputs(mon, x)).clone()
            with torch.no_grad():
                for p in _params(cp):
                    p.add_(1.0)
            assert torch.equal(mon.logits(_inputs(mon, x)), before)


# 2. probe nets are frozen; gradients still reach the activations
def test_nets_frozen_grads_reach_inputs():
    for mon in _net_monitors():
        assert not any(p.requires_grad for p in _params(mon))
        x = [t.clone().requires_grad_() for t in toks(3, 0.0, 2)]
        with torch.enable_grad():
            mon.logits(_inputs(mon, x)).sum().backward()
        assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in x)
        assert all(p.grad is None for p in _params(mon))
        for p in _params(mon):  # a legacy pickle with trainable params: to() freezes the copy
            p.requires_grad_(True)
        assert not any(p.requires_grad for p in _params(mon.to("cpu")))


# 3. calibrating a copy of a bank never changes the original
def _bank():
    return ConceptProbeBank("b", 3, ["c", "d"], W=torch.ones(2, D), b=torch.zeros(2),
                            mu=torch.zeros(2, D), sd=torch.ones(2, D), thr=torch.zeros(2),
                            zero=-torch.ones(2), hundred=torch.ones(2), meta={"z": 2.3263})


def test_bank_copy_calibration_does_not_leak():
    b = _bank()
    thr0, meta0 = b.thr.clone(), dict(b.meta)
    for cp in (b.to("cpu"), dataclasses.replace(b)):  # an independent copy / a shallow one
        calibrate_monitor(cp, rows(50, 0.0, 3), 0.01, concept="c", pos_held=rows(20, 2.0, 4))
        assert cp.thr[0] != thr0[0]
        assert torch.equal(b.thr, thr0) and b.meta == meta0
    single = ConceptProbeBank("s", 3, ["c"], W=torch.ones(1, D), b=torch.zeros(1),
                              mu=torch.zeros(1, D), sd=torch.ones(1, D), thr=torch.zeros(1),
                              zero=-torch.ones(1), hundred=torch.ones(1), meta={"z": 1.0})
    cp = single.to("cpu")
    calibrate_monitor(cp, rows(50, 0.0, 3), 0.05, concept="c")
    assert single.meta == {"z": 1.0} and cp.meta["z"] != 1.0


# 4. EvDetMonitor + concept: only that concept's threshold
def test_evdet_calibration_per_concept():
    prm = {"w": torch.ones(D), "b": 0.0, "mu": torch.zeros(D), "sd": torch.ones(D)}
    mon = K_ev.EvDetMonitor("e", 3, "c", "evdet", prm, 0.5, {"a": 0.2})
    mon.scale_ = 2.0
    out = calibrate_monitor(mon, rows(40, 0.0, 5), 0.1, concept="a")
    assert mon.thr == 0.5 and mon.scale_ == 2.0 and out["scale"] == 2.0
    assert mon.thr_by["a"] == out["thr"] != 0.2
    calibrate_monitor(mon, rows(40, 0.0, 5), 0.1)
    assert mon.thr == out["thr"] and mon.scale_ != 2.0


# 5. / kind strings: "multilayer" is gone; one parser for @vN and @L
def test_kind_parsing():
    assert "multilayer" not in PROBE_KINDS
    with pytest.raises(KeyError):
        parse_kind("multilayer")
    assert parse_kind("pcaressel@v2@16") == KindSpec("pcaressel", (16,), 2)
    assert parse_kind("pcaressel@16@v2") == KindSpec("pcaressel", (16,), 2)
    assert parse_kind("maxpool@24") == KindSpec("maxpool", (24,))
    assert split_kind("pcaressel@v2@16") == ("pcaressel", 16) and split_kind("linear") == (
        "linear", None)
    assert split_version("pcaressel@v2@16") == ("pcaressel@16", 2)
    assert zoo.kind_layers("pcaressel@v2@16", 3) == [16]
    for bad in ("linear@v2", "linear@x", "linear@1@2", "pcaressel@v1@v2", "@3"):
        with pytest.raises(ValueError):
            parse_kind(bad)


# 6. an uncalibrated linear probe has scale 1 (margin = raw)
def test_uncalibrated_linear_scale_one():
    P, N = {"current": {3: rows(20, 2.0, 6)}}, {"current": {3: rows(20, 0.0, 7)}}
    p = fit_probe("linear", P, N, layers=[3], concept="c", name="lin")
    assert p.meta.thr == 0.0 and p.meta.scale == 1.0
    assert torch.equal(p.margin(P), p.raw(P))


# 7. data digests see group boundaries, None groups and layer keys
def test_data_digest_boundaries():
    a, b, c = rows(2, 0.0, 1), rows(2, 0.0, 2), rows(2, 0.0, 3)
    assert data_digest([a, b], [c]) != data_digest([a], [b, c])
    assert data_digest({1: a}, None) != data_digest({1: a})
    assert data_digest({1: a}) != data_digest({2: a})
    assert data_digest({1: [a, b]}, {1: c}) == data_digest({1: [a, b]}, {1: c.clone()})


def _evdet_once(kind, gate, n_cal=16, name="e"):
    buf = K_ev.EvDetBuffer()
    d = 16  # > the PCA rank of the 8 fit rows, so pcares scores are not all 0
    pol = torch.randn(16, d, generator=_g(1)) * 3 + 2
    base = torch.randn(16, d, generator=_g(2))
    cal = torch.randn(n_cal, d, generator=_g(3))
    return K_ev.fit_evdet(buf, 3, "c", pol, base, cal, gate, name=name, kind=kind)


# 8. evdet scale_ is finite with a single calibration row
def test_evdet_scale_single_cal_row():
    mon, info = _evdet_once("pcares", LENIENT, n_cal=1)
    assert mon is not None, info
    assert mon.scale_ == 1.0


# 9. the in-context gate's fail reason, per-kind threshold via GateConfig.tpr_ic_for
def test_evdet_tpr_ic_reason():
    hard = dataclasses.replace(LENIENT, min_tpr_ic=1.01)
    mon, info = _evdet_once("pcares", hard)
    assert mon is None and info["why"] == "tpr_ic"
    mon, info = _evdet_once("pcares", dataclasses.replace(hard, min_tpr_ic_by_kind={"pcares": 0}))
    assert mon is not None, info
    mon, info = _evdet_once("pcares",
                            dataclasses.replace(LENIENT, min_tpr_ic_by_kind={"pcares": 1.01}))
    assert mon is None and info["why"] == "tpr_ic"


# 10. fits leave the global RNG alone and do not depend on it
@pytest.mark.parametrize("kind", ["rlobf_max", "mck_softmax", "nc_ens8_tok"])
def test_fit_rng_isolated(kind):
    multi = kind in zoo.TOKENS_ENS
    P = {2: toks(8, 1.0, 1), 3: toks(8, 1.0, 2)} if multi else toks(8, 1.0, 1)
    N = {2: toks(8, 0.0, 3), 3: toks(8, 0.0, 4)} if multi else toks(8, 0.0, 3)
    x = {2: toks(3, 0.5, 5), 3: toks(3, 0.5, 6)} if multi else toks(3, 0.5, 5)
    out = []
    for s in (1, 2):
        torch.manual_seed(s)
        st = torch.get_rng_state()
        mon, _ = fit_with_info(kind, P, N, name="rng", layer=3, concept="c")
        assert torch.equal(torch.get_rng_state(), st)
        out.append(mon.logits(x).detach())
    assert torch.equal(out[0], out[1])


# 12. small fixes
def test_small_fixes(tmp_path):
    # kind_of an ensemble fit on non-default (depth-rescaled) layers
    P = {L: rows(10, 1.0, L) for L in (1, 2, 3, 5)}
    N = {L: rows(10, 0.0, 10 + L) for L in (1, 2, 3, 5)}
    ens = zoo.fit_kind("ens4_linear", P, N, name="e", layer=3, concept="c", C=0.01, g=_g(0))
    assert kind_of(ens) == "ens4_linear" and kind_of(ens.to("cpu")) == "ens4_linear"
    # calibrate_monitor on {layer: rows}: the batch is the row count, not the layer count
    out = calibrate_monitor(ens, {L: rows(7, 0.0, 20 + L) for L in P}, 0.1)
    assert out["kept"]
    # ood through fit_probe thresholds at gate.fpr
    ref = rows(80, 0.0, 9)
    o = fit_probe("ood", {"current": {3: ref}}, layers=[3], name="ood", k=2, gate=LENIENT)
    assert o.meta.fpr == LENIENT.fpr
    assert o.monitor.thr == fit_ood(ref, 3, name="ood", k=2, fpr=LENIENT.fpr)[0].thr
    # the numpy bank keeps its quality rows
    z = torch.zeros(1, D).numpy()
    nb = K_bank.ProbeBank(["c"], 3, W=z, b=z[:, 0], mu=z, sd=z + 1, quality=[{"auroc": 0.9}])
    nb.save(tmp_path / "b.npz")
    assert K_bank.ProbeBank.load(tmp_path / "b.npz").quality == [{"auroc": 0.9}]
