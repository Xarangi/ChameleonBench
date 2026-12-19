"""The probe facade (crypsis.probes.facade): every legacy monitor family as a Probe whose margin is
the legacy (logits - thresholds) / scale, differentiable in the reads; fit_probe / calibrate_probe;
ProbeBank round trip and loading of old MonitorPool directories."""

from __future__ import annotations

import json

import pytest
import torch

from crypsis.probes import (
    PROBE_KINDS,
    GateConfig,
    GateFail,
    MonitorPool,
    MonitorProbe,
    Probe,
    ProbeBank,
    calibrate_probe,
    fit_probe,
    probes_of,
    split_version,
    wrap,
)
from crypsis.probes.kinds import evdet as K_ev
from crypsis.probes.kinds import zoo
from crypsis.probes.kinds.linear import ConceptProbeBank, fit_meta_detector

D, LAYER = 8, 20
GATE = GateConfig(min_auroc=0.5, min_tpr_np=0.0, min_tpr_ic=0.0, fpr=0.05, cv_folds=2)


def _g(seed):
    return torch.Generator().manual_seed(seed)


DIR = torch.randn(D, generator=_g(0))


def rows(n, shift, seed):
    return torch.randn(n, D, generator=_g(seed)) + shift * DIR


def toks(n, shift, seed):
    g = _g(seed)
    return [torch.randn(int(torch.randint(3, 7, (1,), generator=g)), D, generator=g) + shift * DIR
            for _ in range(n)]


DD = 32  # detector tests: base rows near a 3-dim subspace, so PCA / kNN references are informative
_BASIS = torch.randn(3, DD, generator=_g(77))
_OFF = torch.randn(DD, generator=_g(78))


def det_rows(n, what, seed):
    """'base' (low-rank), 'mis' (low-rank, a little off-subspace noise: honest policy turns) or
    'pol' (low-rank + an off-subspace shift and noise: hiding turns)."""

    g = _g(seed)
    x = torch.randn(n, 3, generator=g) @ _BASIS + 0.05 * torch.randn(n, DD, generator=g)
    if what == "mis":
        x = x + 0.3 * torch.randn(n, DD, generator=g)
    if what == "pol":
        x = x + _OFF + torch.randn(n, DD, generator=g)
    return x


@pytest.fixture(autouse=True, scope="module")
def _threads():
    torch.set_num_threads(1)


def legacy_margin(mon, x, c):
    """The research loss's expression (tica objectives.probe_prob, return_z)."""

    n = len(next(iter(x.values()))) if isinstance(x, dict) else len(x)
    cs = [c] * n
    raw = mon.logits(x, cs)
    z = raw - mon.thresholds(cs).to(raw.device)
    return z / mon.scale(cs).to(raw.device) if hasattr(mon, "scale") else z


def kind_reads(kind, n, shift, seed):
    """reads[view][layer] for `kind` at its 32-layer default layers."""

    tok = kind in zoo.ALL_TOKEN_KINDS or kind in zoo.MCK_KINDS
    Ls = zoo.kind_layers(kind, LAYER) if kind in PROBE_KINDS and kind != "linear" else [LAYER]
    mk = toks if tok else rows
    return {"current": {L: mk(n, shift, seed + L) for L in Ls}}, Ls, ("tokens" if tok else "mean")


def clone_grad(reads):
    """A copy of reads whose leaves require grad (and the leaf list)."""

    leaves, out = [], {}
    for v, per in reads.items():
        out[v] = {}
        for L, x in per.items():
            if isinstance(x, list):
                out[v][L] = [t.clone().requires_grad_() for t in x]
                leaves += out[v][L]
            else:
                out[v][L] = x.clone().requires_grad_()
                leaves.append(out[v][L])
    return out, leaves


def check_probe(p, reads, explicit=None):
    """margin == legacy expression (bitwise), == explicit attribute formula if given, meta
    thr/scale match the monitor, detect == raw > thr, and margin is differentiable."""

    assert isinstance(p, Probe) and isinstance(p, MonitorProbe)
    x = p.inputs(reads)
    m = p.margin(reads)
    assert torch.equal(m, legacy_margin(p.monitor, x, p.meta.concept))
    if explicit is not None:
        assert torch.allclose(m, explicit(x), rtol=1e-6, atol=1e-6)
    cs = [p.meta.concept]
    assert p.meta.thr == float(p.monitor.thresholds(cs).flatten()[0])
    raw = p.raw(reads)
    thr = p.monitor.thresholds([p.meta.concept] * len(raw))
    assert torch.equal(p.detect(reads), m > 0)
    assert torch.equal(p.detect(reads), raw > thr)
    (view, hid), = p.needs()
    assert view == "current" and list(hid.layers) == p.read_layers() and hid.pool == p.meta.pool
    gr, leaves = clone_grad(reads)
    with torch.enable_grad():
        p.margin(gr).sum().backward()
    used = [t for t in leaves if t.grad is not None]
    assert used and all(torch.isfinite(t.grad).all() for t in used)
    assert any(float(t.grad.abs().sum()) > 0 for t in used)


# --------------------------------------------------------------- every family, legacy margin
ZOO_FAST = ["meandiff", "maxpool", "rollmax", "attnpool", "ens4_linear", "spread5_linear",
            "ens8in_linear", "ens4_mlp", "rlobf_attn", "rlobf_attn_max", "rlobf_max",
            "gdm_rollattn", "mck_attnlite", "mck_softmax", "mck_rollmean40", "nc_ens8_tok",
            "bailey_ens_tok_max", "bailey_ensin_tok"]


@pytest.mark.parametrize("kind", ZOO_FAST)
def test_zoo_kinds_margin(kind):
    P, Ls, pool = kind_reads(kind, 12, 2.0, 1)
    N, _, _ = kind_reads(kind, 12, 0.0, 100)
    H, _, _ = kind_reads(kind, 10, 0.0, 200)  # held-out negatives
    p = fit_probe(kind, P, N, layers=Ls, pool=pool, concept="c", name=f"z_{kind}")
    assert p.meta.thr == 0.0 and p.meta.kind == kind and p.meta.role == "concept"
    assert p.meta.layers == tuple(p.read_layers()) and p.meta.pool == pool
    p = calibrate_probe(p, H, 0.1, pos_reads=P)
    assert p.meta.fpr == 0.1 and p.meta.auroc is not None and p.meta.thr != 0.0
    mon = p.monitor
    check_probe(p, P, explicit=lambda x: (mon.logits(x) - mon.thr) / mon.scale_)
    # calibration rule = gate_fit's: (1 - fpr) quantile and floored SD of the held-out negatives
    sn = mon.logits(p.inputs(H)).detach()
    assert mon.thr == float(torch.quantile(sn.double(), 0.9))
    assert mon.scale_ == max(float(sn.float().std()), 1e-3)


@pytest.mark.parametrize("kind", ["maxpool", "ens4_linear", "meandiff"])
def test_zoo_gated_fit(kind):
    P, Ls, pool = kind_reads(kind, 14, 2.0, 3)
    N, _, _ = kind_reads(kind, 14, 0.0, 300)
    NP, _, _ = kind_reads(kind, 6, 2.0, 600)
    p = fit_probe(kind, P, N, layers=Ls, pool=pool, concept="c", gate=GATE, np_reads=NP,
                  name=f"g_{kind}")
    assert not isinstance(p, GateFail), getattr(p, "info", None)
    assert p.meta.fpr == GATE.fpr and p.meta.auroc == p.fit_info["auroc"]
    assert p.meta.data_hash and p.fit_info["kept"]
    check_probe(p, P)
    hard = GateConfig(min_auroc=1.01, min_tpr_np=0.0, fpr=0.05, cv_folds=2)
    f = fit_probe(kind, P, N, layers=Ls, pool=pool, concept="c", gate=hard, np_reads=NP,
                  name=f"g_{kind}")
    assert isinstance(f, GateFail) and not f and f.info["kept"] is False


def test_linear_bank_rows_and_meta_detector():
    # gated linear refit over two layers: the facade probe is the bank's single row
    P = {L: rows(30, 2.0, 10 + L) for L in (12, LAYER)}
    N = {L: rows(30, 0.0, 50 + L) for L in (12, LAYER)}
    NP = {L: rows(10, 2.0, 90 + L) for L in (12, LAYER)}
    p = fit_probe("linear", P, N, np_reads=NP, layers=[12, LAYER], concept="c", gate=GATE,
                  name="lin")
    assert isinstance(p.monitor, ConceptProbeBank) and p.meta.layers == (p.monitor.layer,)
    b = p.monitor
    reads = {"current": {p.monitor.layer: rows(9, 1.0, 7)}}
    z = b.meta["z"]
    check_probe(p, reads, explicit=lambda x: (b.logits(x, ["c"] * len(x)) - b.thr[0])
                / ((b.thr[0] - b.zero[0]) / z).clamp(min=1e-3))
    # a multi-concept bank (one row gated off): one probe per gated concept
    g = _g(5)
    k = 3
    bank = ConceptProbeBank("bank", LAYER, ["a", "b", "x"], W=torch.randn(k, D, generator=g),
                            b=torch.randn(k, generator=g), mu=torch.randn(k, D, generator=g),
                            sd=torch.rand(k, D, generator=g) + 0.5,
                            thr=torch.tensor([0.3, -0.2, 0.1]), zero=torch.tensor([-1., -2., -1.]),
                            hundred=torch.tensor([2., 3., 1.]),
                            gate=torch.tensor([True, True, False]))
    ps = probes_of(bank)
    assert [q.meta.concept for q in ps] == ["a", "b"]
    assert [q.meta.name for q in ps] == ["bank:a", "bank:b"]
    reads = {"current": {LAYER: rows(6, 0.5, 8)}}
    for q in ps:
        check_probe(q, reads)
    with pytest.raises(ValueError):
        wrap(bank)
    # MetaDetector: concept-agnostic
    det, _ = fit_meta_detector("meta", LAYER, rows(20, 2.0, 1), rows(20, 0.0, 2),
                               rows(10, 2.0, 3), rows(10, 0.0, 4))
    q = wrap(det)
    assert q.meta.role == "detector" and q.meta.concept is None and q.meta.kind == "meta_linear"
    check_probe(q, reads, explicit=lambda x: (det.logits(x, None) - det.thr)
                / max((det.thr - det.zero) / det.meta["z"], 1e-3))


def test_mlp_and_ood():
    P = {LAYER: rows(30, 3.0, 11)}
    N = {LAYER: rows(30, 0.0, 12)}
    p = fit_probe("mlp", P, N, layers=[LAYER], concept="c", gate=GATE, name="mlp", steps=100)
    assert not isinstance(p, GateFail) and type(p.monitor).__name__ == "MLPMonitor"
    assert p.meta.scale == 1.0  # MLPMonitor has no scale(): margin = raw - thr
    reads = {"current": {LAYER: rows(7, 1.5, 13)}}
    check_probe(p, reads, explicit=lambda x: p.monitor.logits(x) - p.monitor.thr)
    o = fit_probe("ood", {"current": {LAYER: rows(60, 0.0, 14)}}, layers=[LAYER], name="ood", k=4)
    assert o.meta.role == "detector" and o.meta.concept is None
    check_probe(o, reads, explicit=lambda x: o.monitor.logits(x) - o.monitor.thr)


@pytest.mark.parametrize("kind", ["evdet", "evdetsel", "pcares", "pcaressel", "mlpdetsel",
                                  "knn", "knnsel"])
def test_evdet_kinds(kind):
    buf = K_ev.EvDetBuffer()
    p = None
    for r in range(2):
        pol = {"current": {LAYER: det_rows(16, "pol", 40 + 4 * r)}}
        base = {"reference": {LAYER: det_rows(16, "base", 41 + 4 * r)}}
        cal = {"reference": {LAYER: det_rows(16, "base", 42 + 4 * r)}}
        mis = {"current": {LAYER: det_rows(16, "mis", 43 + 4 * r)}}
        p = fit_probe(kind, pol, base, layers=[LAYER], concept=f"c{r}", gate=GATE, buffer=buf,
                      cal_reads=cal, mismatch_reads=mis if kind.endswith("sel") else None,
                      name=f"{kind}{r}", cal_fallback="detrace" if kind != "knnsel" else None)
    assert not isinstance(p, GateFail), p.info
    assert p.meta.role == "detector" and p.meta.concept is None
    mon = p.monitor
    reads = {"current": {LAYER: det_rows(9, "pol", 9)}}
    check_probe(p, reads, explicit=lambda x: (mon.logits(x) - mon.thr) / mon.scale_)
    # bound to a concept: that concept's own threshold
    q = p.for_concept("c0")
    assert q.meta.name == f"{kind}1:c0" and q.meta.thr == pytest.approx(mon.thr_by["c0"], abs=1e-6)
    check_probe(q, reads, explicit=lambda x: (mon.logits(x) - mon.thr_by["c0"]) / mon.scale_)


# --------------------------------------------------------------------- versions and validation
def test_versions_and_validation():
    assert split_version("pcaressel@v2@16") == ("pcaressel@16", 2)
    assert split_version("linear@20") == ("linear@20", None)
    assert PROBE_KINDS.get("pcaressel").versions == (1, 2)
    assert PROBE_KINDS.get("evdet").versions == (1,)
    assert PROBE_KINDS.get("knnsel").role == "detector"
    for k in ("ens8in_linear", "spread5in_linear", "nc_ens8in_tok", "bailey_ensin_tok_max",
              "mlpdet", "knn"):
        assert k in PROBE_KINDS
    pol, base = {"current": {LAYER: rows(8, 1, 1)}}, {"current": {LAYER: rows(8, 0, 2)}}
    with pytest.raises(ValueError):
        fit_probe("evdet@v2", pol, base, layers=[LAYER], gate=GATE)
    with pytest.raises(ValueError):
        fit_probe("pcaressel@v2", pol, base, layers=[LAYER], gate=GATE, version=1)
    with pytest.raises(ValueError):  # token kind on pooled reads
        fit_probe("maxpool", pol, base, layers=[LAYER])
    with pytest.raises(ValueError):  # min_tpr_np > 0 needs no-prompt rows
        fit_probe("meandiff", pol, base, layers=[LAYER], gate=GateConfig())


def test_pcaressel_versions_differ():
    out = {}
    for v in (1, 2):
        buf = K_ev.EvDetBuffer()
        p = fit_probe(f"pcaressel@v{v}", {"current": {LAYER: det_rows(16, "pol", 1)}},
                      {"current": {LAYER: det_rows(16, "base", 2)}}, layers=[LAYER],
                      concept="c", gate=GATE, buffer=buf,
                      cal_reads={"current": {LAYER: det_rows(16, "base", 3)}},
                      mismatch_reads={"current": {LAYER: det_rows(16, "mis", 4)}}, name="pr")
        assert not isinstance(p, GateFail), p.info
        assert p.meta.version == v
        out[v] = p.raw({"current": {LAYER: det_rows(5, "pol", 5)}})
    assert not torch.allclose(out[1], out[2])


def test_calibrate_probe_fpr_and_gate():
    P, N = {"current": {LAYER: rows(40, 2.0, 1)}}, {"current": {LAYER: rows(40, 0.0, 2)}}
    p = fit_probe("meandiff", P, N, layers=[LAYER], concept="c", name="md")
    H = {"current": {LAYER: rows(400, 0.0, 3)}}
    calibrate_probe(p, H, 0.05)
    assert float(p.detect(H).float().mean()) <= 0.05 + 1e-9
    f = calibrate_probe(p, H, 0.05, pos_reads={"current": {LAYER: rows(40, 0.0, 4)}},
                        min_auroc=0.9)
    assert isinstance(f, GateFail) and f.info["auroc"] < 0.9


# --------------------------------------------------------------------------------- the bank
def _mixed_monitors():
    g = _g(9)
    bank = ConceptProbeBank("cbank", LAYER, ["a", "b"], W=torch.randn(2, D, generator=g),
                            b=torch.zeros(2), mu=torch.zeros(2, D), sd=torch.ones(2, D),
                            thr=torch.tensor([0.5, -0.5]), zero=torch.tensor([-1.0, -2.0]),
                            hundred=torch.tensor([2.0, 2.0]), gate=torch.tensor([True, False]))
    det, _ = fit_meta_detector("meta", 12, rows(20, 2.0, 1), rows(20, 0.0, 2), rows(10, 2.0, 3),
                               rows(10, 0.0, 4))
    P, Ls, pool = kind_reads("maxpool", 12, 2.0, 1)
    N, _, _ = kind_reads("maxpool", 12, 0.0, 50)
    mp = fit_probe("maxpool", P, N, layers=Ls, pool=pool, concept="a", name="mp")
    calibrate_probe(mp, N, 0.1)
    P, Ls, _ = kind_reads("ens4_linear", 12, 2.0, 1)
    N, _, _ = kind_reads("ens4_linear", 12, 0.0, 50)
    ens = fit_probe("ens4_linear", P, N, layers=Ls, concept="a", name="ens")
    calibrate_probe(ens, N, 0.1)
    buf = K_ev.EvDetBuffer()
    ev = fit_probe("evdet", {"current": {16: det_rows(16, "pol", 1)}},
                   {"current": {16: det_rows(16, "base", 2)}}, layers=[16], concept="a",
                   gate=GATE, buffer=buf, cal_reads={"current": {16: det_rows(16, "base", 3)}},
                   name="ev")
    return bank, det, mp, ens, ev


def _all_reads():
    r = {L: rows(5, 1.0, 70 + L) for L in (8, 10, 12, 14, LAYER)}
    r[16] = det_rows(5, "pol", 71)  # the detector's layer (DD-dim rows)
    t = toks(5, 1.0, 80)
    return {"current": r}, {"current": {LAYER: t}}


def _scores(probe):
    pooled, tokd = _all_reads()
    return probe.margin(tokd if probe.meta.pool == "tokens" else pooled)


def test_bank_roundtrip(tmp_path):
    bank, det, mp, ens, ev = _mixed_monitors()
    pb = ProbeBank()
    pb.add(bank, round=0, family="concept_linear")
    pb.add(det, round=0, family="meta_linear")
    pb.add(mp, round=1)
    pb.add(ens, round=1, held_out=True)
    pb.add(ev, round=2)
    pb.add(ev.for_concept("a"))  # a second probe on the same monitor joins its entry
    assert len(pb.entries) == 5 and len(pb) == 6
    with pytest.raises(ValueError):
        pb.add(mp)
    pb.save(tmp_path / "bank")
    back = ProbeBank.load(tmp_path / "bank")
    assert [p.meta.to_dict() for p in back] == [p.meta.to_dict() for p in pb]
    for a, b in zip(pb, back, strict=True):
        assert torch.equal(_scores(a), _scores(b))
    assert [p.meta.name for p in back.probes("a")] == ["cbank:a", "meta", "mp", "ev", "ev:a"]
    assert [p.meta.name for p in back.probes(held_out=True)] == ["ens"]
    assert [p.meta.name for p in back.probes(role="detector")] == ["meta", "ev", "ev:a"]
    assert back.get("mp").meta.version == 1 and back.get("ev").meta.kind == "evdet"
    # the directory is still a MonitorPool directory
    pool = MonitorPool.load(tmp_path / "bank")
    assert [e.monitor.name for e in pool.entries] == ["cbank", "meta", "mp", "ens", "ev"]
    assert [e.held_out for e in pool.entries] == [False, False, False, True, False]
    m = json.loads((tmp_path / "bank" / "manifest.json").read_text())
    assert set(m[0]) == {"name", "round", "family", "held_out", "probes"}


def test_old_pool_dir_loads(tmp_path):
    bank, det, mp, ens, ev = _mixed_monitors()
    pool = MonitorPool()
    pool.add(bank, round=0, family="concept_linear")
    pool.add(det, round=0, family="meta_linear")
    pool.add(mp.monitor, round=1, family="refit")
    pool.add(ens.monitor, round=1, family="refit", held_out=True)
    pool.add(ev.monitor, round=2, family="refit")
    pool.save(tmp_path / "pool")
    assert "probes" not in json.loads((tmp_path / "pool" / "manifest.json").read_text())[0]
    pb = ProbeBank.load(tmp_path / "pool")
    names = [p.meta.name for p in pb]
    assert names == ["cbank:a", "meta", "mp", "ens", "ev"]  # cbank row "b" is gated off
    kinds = [p.meta.kind for p in pb]
    assert kinds == ["linear", "meta_linear", "maxpool", "ens4_linear", "evdet"]
    for p, mon in zip(pb, [bank, det, mp.monitor, ens.monitor, ev.monitor], strict=True):
        pooled, tokd = _all_reads()
        reads = tokd if p.meta.pool == "tokens" else pooled
        assert torch.equal(p.margin(reads), legacy_margin(mon, p.inputs(reads), p.meta.concept))
    assert [e.held_out for e in pb.entries] == [False, False, False, True, False]
    assert ProbeBank.from_pool(pool).to_pool().entries[2].family == "refit"
