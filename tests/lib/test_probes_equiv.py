"""crypsis.probes vs the snapshot (next_chameleons.tica.*) on fixed synthetic activations."""

from __future__ import annotations

import importlib

import pytest
import torch

from crypsis.probes.gates import GateConfig
from crypsis.probes.kinds import evdet as nev
from crypsis.probes.kinds import zoo as nzoo
from next_chameleons.tica import adaptive as oad
from next_chameleons.tica import evdet_defender as oev
from next_chameleons.tica import monitors as omon
from next_chameleons.tica import probe_zoo as ozoo

nf = importlib.import_module("crypsis.probes.fit")  # the package's `fit` attr is the function

D, LAYER = 8, 20
ACFG = oad.AdaptiveConfig(refit_cv_folds=2, refit_min_auroc=0.9, refit_min_tpr_np=0.5,
                          refit_min_tpr_ic=0.3, refit_C=0.01)
GATE = GateConfig.from_refit(ACFG)


def _gen(seed):
    return torch.Generator().manual_seed(seed)


DIR = torch.randn(D, generator=_gen(0))


def rows(n, shift, seed):
    return torch.randn(n, D, generator=_gen(seed)) + shift * DIR


def toks(n, shift, seed):
    g = _gen(seed)
    return [torch.randn(int(torch.randint(3, 7, (1,), generator=g)), D, generator=g) + shift * DIR
            for _ in range(n)]


def inputs(kind, seed=1):
    """(P, N, NP) shaped for `kind` at the 32-layer default layer sets."""

    if kind == "meandiff":
        return rows(16, 1.5, seed), rows(16, 0.0, seed + 1), rows(8, 1.5, seed + 2)
    if kind in nzoo.ENS_KINDS:
        Ls = ozoo.kind_layers(kind, LAYER)
        return tuple({L: rows(n, s, seed + 10 * i + L) for L in Ls}
                     for i, (n, s) in enumerate(((16, 1.5), (16, 0.0), (8, 1.5))))
    if kind in nzoo.TOKENS_ENS:
        Ls = ozoo.kind_layers(kind, LAYER)
        return tuple({L: toks(n, s, seed + 10 * i + L) for L in Ls}
                     for i, (n, s) in enumerate(((12, 1.5), (12, 0.0), (6, 1.5))))
    return toks(12, 1.5, seed), toks(12, 0.0, seed + 1), toks(6, 1.5, seed + 2)


def same_mon(a, b, x):
    assert (a is None) == (b is None)
    if a is None:
        return
    assert type(a).__name__ == type(b).__name__
    assert torch.equal(a.thresholds(["c"]).float(), b.thresholds(["c"]).float())
    assert torch.equal(a.logits(x, ["c"]).detach().cpu(), b.logits(x, ["c"]).detach().cpu())
    if hasattr(a, "scale_"):
        assert a.scale_ == b.scale_


# ens8_mlp is ens4_mlp's code path on more layers (and the slowest fit on CPU): skipped
# (kinds the snapshot has; the later research kinds are checked against their oracles in
# test_probes_deltas.py)
ALL_ZOO = [k for k in dict.fromkeys((*nzoo.ZOO_KINDS, *nzoo.MCK_KINDS)) if k != "ens8_mlp"
           and k in (*ozoo.ZOO_KINDS, *ozoo.MCK_KINDS)]


@pytest.fixture(autouse=True, scope="module")
def _depth32():
    ozoo.set_zoo_depth(32)
    torch.set_num_threads(1)


@pytest.mark.parametrize("kind", ALL_ZOO)
def test_zoo_gate_fit(kind):
    P, N, NP = inputs(kind)
    mo, io = ozoo.gate_fit(kind, P, N, NP, ACFG, name=f"t_{kind}", layer=LAYER, concept="c")
    mn, inn = nf.fit_with_info(kind, P, N, NP, GATE, name=f"t_{kind}", layer=LAYER,
                               concept="c", C=ACFG.refit_C)
    assert io == inn
    same_mon(mo, mn, NP)


def _rd(mod, layers, cap=0):
    rd = mod.RefitData(layers=layers, concept="c")
    for i in range(30):
        pooled = {L: torch.cat([rows(1, 1.5, 100 + i + L), rows(1, 0.0, 200 + i + L),
                                rows(1, 1.5, 300 + i + L)]) for L in layers}
        for k, r in (("pos", 0), ("neg", 1), ("np", 2)):
            rd.add(k, pooled, r, cap=cap)
    return rd


def test_linear_mlp_ood_evdet():
    # linear (two layers: the bank keeps the best one) and mlp, via RefitData
    ro, rn = _rd(oad, [12, LAYER], cap=24), _rd(nf, [12, LAYER], cap=24)
    assert ro.counts() == rn.counts() == (24, 24, 24) and ro.ready() == rn.ready()
    for L in ro.layers:
        for a, b in ((ro.pos, rn.pos), (ro.neg, rn.neg), (ro.np_pos, rn.np_pos)):
            assert all(torch.equal(x, y) for x, y in zip(a[L], b[L], strict=True))
    x = rows(10, 0.7, 9)
    bo, io = oad.fit_refit_bank(ro, "c", "lin", ACFG, exclude_layers={12})
    bn, inn = nf.fit_with_info("linear", rn.pos, rn.neg, rn.np_pos, GATE, name="lin",
                               concept="c", C=ACFG.refit_C, exclude_layers={12})
    assert io == inn
    same_mon(bo, bn, x)
    mo, io = oad.fit_refit_mlp(ro, "c", "mlp", ACFG, LAYER)
    mn, inn = nf.fit_with_info("mlp", {LAYER: rn.pos[LAYER]}, {LAYER: rn.neg[LAYER]},
                               {LAYER: rn.np_pos[LAYER]}, GATE, name="mlp", concept="c")
    assert io == inn
    same_mon(mo, mn, x)
    ref = rows(60, 0.0, 7)
    oo, io = oad.fit_ood(ref, LAYER, name="ood", k=4)
    on, inn = nf.fit_with_info("ood", ref, layer=LAYER, name="ood", k=4)
    assert io == inn
    same_mon(oo, on, x)
    for kind in oev.KINDS:  # two refits each (snapshot kinds; later ones: test_probes_deltas): the second sees the buffer of the first
        bo_, bn_ = oev.EvDetBuffer(), nev.EvDetBuffer()
        for r in range(2):
            pol, base, cal, mis = (rows(16, s, 40 + 4 * r + j) for j, s in
                                   enumerate((1.5, 0.0, 0.0, 0.2)))
            kw = dict(name=f"{kind}{r}", kind=kind, mis_rows=mis)
            o = oev.fit_evdet(bo_, LAYER, "c", pol, base, cal, ACFG, **kw)
            n = nev.fit_evdet(bn_, LAYER, "c", pol, base, cal, GATE, C=ACFG.refit_C, **kw)
            # the snapshot reports a failed in-context TPR gate as "tpr_np" (crypsis: "tpr_ic")
            why = {"tpr_np": "tpr_ic"}.get(o[1].get("why"), o[1].get("why"))
            assert {**o[1], "why": why} == n[1]
            same_mon(o[0], n[0], x)


def test_batched_logistic_matches_serial():
    xs = [torch.cat([rows(20, 1.0, s), rows(25 + s, 0.0, s + 50)]) for s in range(3)]
    ys = [torch.cat([torch.ones(20), torch.zeros(len(x) - 20)]) for x in xs]
    for (w, b, mu, sd), x, y in zip(nf.fit_logistic_many(xs, ys, 0.05), xs, ys, strict=True):
        w1, b1, mu1, sd1 = nf.fit_logistic(x, y, 0.05)
        wo, bo, _, _ = omon.fit_logistic(x, y, 0.05)
        assert torch.equal(w1, wo) and b1 == bo
        assert torch.allclose(w, w1, atol=1e-4) and abs(b - b1) < 1e-4
        assert torch.equal(mu, mu1) and torch.equal(sd, sd1)


def test_batched_logistic_stops_when_only_rounding_is_left(monkeypatch):
    # tol = 0 can never be met: the fit must still end after a few steps, at the same float32 weights
    xs = [torch.cat([rows(20, 1.0, s), rows(25, 0.0, s + 50)]) for s in range(3)]
    ys = [torch.cat([torch.ones(20), torch.zeros(25)])] * 3
    n, real = [], torch.linalg.cholesky_ex
    monkeypatch.setattr(torch.linalg, "cholesky_ex", lambda *a, **k: n.append(1) or real(*a, **k))
    got = nf.fit_logistic_many(xs, ys, 1.0, tol=0.0)
    assert len(n) < 25
    for (w, b, *_), x, y in zip(got, xs, ys, strict=True):
        w1, b1, *_ = nf.fit_logistic(x, y, 1.0)
        assert torch.allclose(w, w1, atol=1e-4) and abs(b - b1) < 1e-4




