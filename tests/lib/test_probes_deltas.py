"""Research deltas ported into crypsis.probes vs the research ("oracle") code they came from.

- detrace (531f65f) probe_zoo: the in-band ensemble kinds (ens8in_*, spread5in_linear,
  nc_ens8in_tok, bailey_ensin_tok[_max]) and the always-on fpr_split / n_cal gate log.
- capfix-det (d87a60b) evdet_defender: mlpdet / knn kinds, pcaressel@2, EvDetBuffer(max_rows),
  per-kind in-context TPR gate, pooled-calibration fallback ("capfix").
- detrace (531f65f) evdet_defender: mlpdet kinds, pooled-calibration fallback ("detrace").

The oracle packages are also called next_chameleons (the in-tree one is the 10-31 snapshot), so each
oracle runs ONCE in a subprocess over all cases; it returns plain data only (tensors, floats, dicts,
lists, str), extracted by the same record functions (`_RECORDS`) the crypsis side uses.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ORACLES = Path("/project/aip-rrabba/sneheel/crypsis/oracles")
DETRACE, CAPFIX = ORACLES / "detrace-531f65f", ORACLES / "capfix-det-d87a60b"
TESTDEPS = os.environ.get("CRYPSIS_TESTDEPS", "/project/aip-rrabba/sneheel/crypsis/testdeps")
if not all((p / "src/next_chameleons/tica").is_dir() for p in (DETRACE, CAPFIX)):
    pytest.skip("oracle checkouts missing", allow_module_level=True)

from crypsis.probes.gates import GateConfig  # noqa: E402
from crypsis.probes.kinds import evdet as nev  # noqa: E402
from crypsis.probes.kinds import zoo as nzoo  # noqa: E402
from next_chameleons.tica import evdet_defender as sev  # noqa: E402  (snapshot, in-process)

nf = importlib.import_module("crypsis.probes.fit")

torch.set_num_threads(1)

D, LAYER = 8, 20
CFG = dict(refit_cv_folds=2, refit_min_auroc=0.9, refit_min_tpr_np=0.5, refit_min_tpr_ic=0.3,
           refit_C=0.01)
KNN_TPR = {"knn": 0.2}  # capfix detector_min_tpr_ic
GATE = GateConfig(min_auroc=0.9, min_tpr_np=0.5, min_tpr_ic=0.3, fpr=0.01, cv_folds=2)

# Record extraction, exec'd here AND in the oracle subprocess (identical extraction on both sides).
_RECORDS = r'''
import torch

def _plain(v):
    if torch.is_tensor(v):
        return v.detach().cpu().clone()
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v

def zoo_rec(m, info, NP):
    r = {"info": _plain(info), "mon": None}
    if m is not None:
        r["mon"] = {"cls": type(m).__name__, "thr": m.thresholds(["c"]).float().clone(),
                    "logits": m.logits(NP, ["c"]).detach().cpu().clone(),
                    "scale": getattr(m, "scale_", None)}
    return r

def ev_rec(m, info, x):
    r = {"info": _plain(info), "mon": None}
    if m is not None:
        r["mon"] = {"cls": type(m).__name__, "kind": m.kind, "thr": float(m.thr),
                    "thr_by": dict(m.thr_by), "scale": getattr(m, "scale_", None),
                    "prm": _plain(m.prm), "scores": m.logits(x).detach().cpu().clone(),
                    "thresholds": m.thresholds(["a", "b", "zz"]).clone()}
    return r

def exc_rec(e):
    return {"exc": [type(e).__name__, str(e)]}

def buf_rec(buf, L):
    return {k: [[c, r.clone()] for c, r in getattr(buf, k)[L]]
            for k in ("P", "N", "cal", "M", "cal_pol")}

def run_ev(fit, Buffer, case, gate, **kw):
    buf = Buffer(max_rows=case["max_rows"]) if case["max_rows"] else Buffer()
    out = []
    for s in case["steps"]:
        try:
            m, info = fit(buf, s["L"], s["concept"], s["pol"], s["base"], s["cal"], gate,
                          name=s["name"], kind=case["kind"], mis_rows=s["mis"], **kw)
            out.append(ev_rec(m, info, case["x"]))
        except Exception as e:
            out.append(exc_rec(e))
    return {"steps": out, "buf": buf_rec(buf, case["steps"][0]["L"])}
'''
exec(_RECORDS, globals())  # noqa: S102

_SCRIPT = _RECORDS + r'''
import sys
torch.set_num_threads(1)
src, dst = sys.argv[1], sys.argv[2]
J = torch.load(src, weights_only=False)
from next_chameleons.tica import adaptive as ad
cfg = ad.AdaptiveConfig(**J["cfg"])
res = {}
if J["what"] == "zoo":
    from next_chameleons.tica import probe_zoo as z
    z.set_zoo_depth(32)
    for c in J["cases"]:
        r = {"layers": list(z.kind_layers(c["kind"], J["layer"]))}
        try:
            m, info = z.gate_fit(c["kind"], c["P"], c["N"], c["NP"], cfg, name=c["name"],
                                 layer=J["layer"], concept="c")
            r.update(zoo_rec(m, info, c["NP"]))
        except Exception as e:
            r.update(exc_rec(e))
        res[c["id"]] = r
else:
    from next_chameleons.tica import evdet_defender as ev
    for c in J["cases"]:
        res[c["id"]] = run_ev(ev.fit_evdet, ev.EvDetBuffer, c, cfg)
torch.save(res, dst)
'''


def _run_oracle(root: Path, job: dict, tmp: Path) -> dict:
    tmp.mkdir(parents=True, exist_ok=True)
    src, dst = tmp / "in.pt", tmp / "out.pt"
    torch.save(job, src)
    env = {**os.environ, "PYTHONPATH": f"{root}/src:{TESTDEPS}", "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-c", _SCRIPT, str(src), str(dst)], env=env, cwd=tmp,
                       capture_output=True, text=True, timeout=1800)
    assert p.returncode == 0, p.stderr[-4000:]
    return torch.load(dst, weights_only=False)


def same(a, b, path="r"):
    """Exact structural equality (tensors: torch.equal + dtype; floats: == or both NaN)."""

    if torch.is_tensor(a) or torch.is_tensor(b):
        assert torch.is_tensor(a) and torch.is_tensor(b), path
        assert a.dtype == b.dtype and a.shape == b.shape, (path, a.dtype, b.dtype, a.shape, b.shape)
        assert torch.equal(a, b), (path, (a - b).abs().max() if a.is_floating_point() else None)
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), (path, sorted(a), sorted(b))
        for k in a:
            same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            same(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float) and math.isnan(a):
        assert math.isnan(b), path
    else:
        assert type(a) is type(b) and a == b, (path, a, b)


def _gen(seed):
    return torch.Generator().manual_seed(seed)


# ------------------------------------------------------------------------------- zoo (detrace)
DIR = torch.randn(D, generator=_gen(0))


def rows(n, shift, seed):
    return torch.randn(n, D, generator=_gen(seed)) + shift * DIR


def toks(n, shift, seed):
    g = _gen(seed)
    return [torch.randn(int(torch.randint(3, 7, (1,), generator=g)), D, generator=g) + shift * DIR
            for _ in range(n)]


# ens8in_mlp is ens4_mlp's code path on 8 layers; kept while the file stays a few minutes on CPU
NEW_ZOO = ["ens8in_linear", "ens8in_mlp", "spread5in_linear", "nc_ens8in_tok", "bailey_ensin_tok",
           "bailey_ensin_tok_max"]


def zoo_inputs(kind, seed=1):
    Ls = nzoo.kind_layers(kind, LAYER)
    if kind in nzoo.ENS_KINDS:
        return tuple({L: rows(n, s, seed + 10 * i + L) for L in Ls}
                     for i, (n, s) in enumerate(((16, 1.5), (16, 0.0), (8, 1.5))))
    return tuple({L: toks(n, s, seed + 10 * i + L) for L in Ls}
                 for i, (n, s) in enumerate(((12, 1.5), (12, 0.0), (6, 1.5))))


ZOO_CASES = {k: dict(zip(("P", "N", "NP"), zoo_inputs(k), strict=True)) for k in NEW_ZOO}


@pytest.fixture(scope="module")
def zoo_oracle(tmp_path_factory):
    cases = [{"id": k, "kind": k, "name": f"t_{k}", **v} for k, v in ZOO_CASES.items()]
    return _run_oracle(DETRACE, {"what": "zoo", "cfg": CFG, "layer": LAYER, "cases": cases},
                       tmp_path_factory.mktemp("zoo"))


def _crypsis_zoo(kind, gate):
    c = ZOO_CASES[kind]
    m, info = nf.fit_with_info(kind, c["P"], c["N"], c["NP"], gate, name=f"t_{kind}",
                               layer=LAYER, concept="c", C=CFG["refit_C"])
    return zoo_rec(m, info, c["NP"])


def test_new_zoo_kinds_registered():
    for k in ("ens8in_linear", "ens8in_mlp", "spread5in_linear"):
        assert k in nzoo.ENS_KINDS
    for k in ("nc_ens8in_tok", "bailey_ensin_tok", "bailey_ensin_tok_max"):
        assert k in nzoo.TOKENS_ENS


@pytest.mark.parametrize("kind", NEW_ZOO)
def test_zoo_kind_vs_detrace(kind, zoo_oracle):
    o = zoo_oracle[kind]
    assert "exc" not in o, o.get("exc")
    assert nzoo.kind_layers(kind, LAYER) == o["layers"]
    # detrace logs fpr_split / n_cal on every zoo gate: crypsis does with log_fpr_split=True
    n = _crypsis_zoo(kind, dataclasses.replace(GATE, log_fpr_split=True))
    same({k: o[k] for k in ("info", "mon")}, n)
    # default gate: the same fit, minus the two log-only keys
    d = _crypsis_zoo(kind, GATE)
    same({k: v for k, v in o["info"].items() if k not in ("fpr_split", "n_cal")}, d["info"])
    same(o["mon"], d["mon"])


def test_zoo_cases_exercise_both_gate_outcomes(zoo_oracle):
    kept = [zoo_oracle[k]["info"].get("kept") for k in NEW_ZOO]
    assert any(kept), kept
    assert any("fpr_split" in zoo_oracle[k]["info"] for k in NEW_ZOO)


# ---------------------------------------------------------------------- evdet (capfix, detrace)
# D = 96 > PCA_K so pcares* has a non-trivial residual: base rows live near a 24-dim subspace;
# the policy adds a direction outside it, the mismatch rows a weaker second one.
DE = 96
_B = torch.linalg.qr(torch.randn(DE, 24, generator=_gen(5)))[0].T


def _off_subspace(seed):
    v = torch.randn(DE, generator=_gen(seed))
    v = v - _B.T @ (_B @ v)
    return v / v.norm()


EDIR, EDIR2 = _off_subspace(6), _off_subspace(7)


def base_like(n, seed):
    g = _gen(seed)
    return 2 * torch.randn(n, 24, generator=g) @ _B + 0.05 * torch.randn(n, DE, generator=g)


def _step(kind, tag, r, concept, shift, n_cal, seed):
    base = base_like(16, seed)
    pol = base + shift * EDIR + 0.05 * torch.randn(16, DE, generator=_gen(seed + 1))
    cal = base_like(n_cal, seed + 2) if n_cal else torch.zeros(0, DE)
    mis = base_like(8, seed + 3) + 0.3 * EDIR2
    return {"L": LAYER, "concept": concept, "pol": pol, "base": base, "cal": cal, "mis": mis,
            "name": f"{kind}_{tag}_{r}"}


# (concept, policy shift, n calibration rows): "main" has an empty draw for a concept with no cal
# rows of its own (pooled fallback) and a no-signal refit; "empty_first" starts with an empty
# pooled set (both fallbacks report an error) and later calibrates concept a on pooled rows.
SEQS = {"main": [("a", 3.0, 12), ("b", 3.0, 0), ("a", 0.0, 10), ("b", 2.0, 8)],
        "empty_first": [("a", 3.0, 0), ("b", 3.0, 12), ("a", 3.0, 6)],
        # a large shift: the label-free cosine kNN only separates far-off policy states
        "far": [("a", 40.0, 12), ("b", 40.0, 6), ("a", 40.0, 8)]}
NOEMPTY = {"plain": [("a", 3.0, 12), ("b", 3.0, 6), ("a", 0.0, 10), ("b", 2.0, 8)]}
X_PROBE = torch.cat([base_like(5, 900), base_like(5, 901) + 3.0 * EDIR])


def ev_case(kind, tag, spec, max_rows=0):
    steps = [_step(kind, tag, r, c, s, nc, 1000 * (1 + list(SEQS | NOEMPTY).index(tag)) + 10 * r)
             for r, (c, s, nc) in enumerate(spec)]
    return {"id": f"{kind}/{tag}", "kind": kind, "max_rows": max_rows, "steps": steps,
            "x": X_PROBE}


CAP_KINDS = list(nev.KINDS)  # all 8
DET_KINDS = [k for k in nev.KINDS if not k.startswith("knn")]  # detrace has no knn
MAX_ROWS = 40  # 16 forks per refit: the policy/base lists trim from the third refit on
CAP_CASES = {f"{k}/{t}": ev_case(k, t, s, MAX_ROWS) for k in CAP_KINDS for t, s in SEQS.items()}
DET_CASES = {f"{k}/{t}": ev_case(k, t, s) for k in DET_KINDS for t, s in SEQS.items()}


@pytest.fixture(scope="module")
def cap_oracle(tmp_path_factory):
    job = {"what": "evdet", "cfg": {**CFG, "detector_min_tpr_ic": KNN_TPR},
           "cases": list(CAP_CASES.values())}
    return _run_oracle(CAPFIX, job, tmp_path_factory.mktemp("cap"))


@pytest.fixture(scope="module")
def det_oracle(tmp_path_factory):
    job = {"what": "evdet", "cfg": CFG, "cases": list(DET_CASES.values())}
    return _run_oracle(DETRACE, job, tmp_path_factory.mktemp("det"))


def _crypsis_ev(case, gate, **kw):
    return run_ev(nev.fit_evdet, nev.EvDetBuffer, case, gate, C=CFG["refit_C"], **kw)


def _oracle_why(rec):
    """The oracles report a failed in-context TPR gate as why="tpr_np"; crypsis names it "tpr_ic"
    (audit fix 12-20). Everything else is compared exactly."""

    info = rec.get("info")
    if isinstance(info, dict) and info.get("why") == "tpr_np":
        return {**rec, "info": {**info, "why": "tpr_ic"}}
    return rec


def _same_run(o, n):
    for i, (a, b) in enumerate(zip(o["steps"], n["steps"], strict=True)):
        a = _oracle_why(a)
        if "exc" in a or "exc" in b:  # the same exception type (and message) on both sides
            assert "exc" in a and "exc" in b, (i, a.get("exc"), b.get("exc"))
        same(a, b, f"step{i}")
    same(o["buf"], n["buf"], "buf")


@pytest.mark.parametrize("cid", list(CAP_CASES))
def test_evdet_vs_capfix(cid, cap_oracle):
    case = CAP_CASES[cid]
    gate = dataclasses.replace(GATE, min_tpr_ic_by_kind=dict(KNN_TPR))
    n = _crypsis_ev(case, gate, version=2 if case["kind"] == "pcaressel" else 1,
                    cal_fallback="capfix")
    _same_run(cap_oracle[cid], n)


@pytest.mark.parametrize("cid", list(DET_CASES))
def test_evdet_vs_detrace(cid, det_oracle):
    n = _crypsis_ev(DET_CASES[cid], GATE, version=1, cal_fallback="detrace")
    _same_run(det_oracle[cid], n)


def test_evdet_cases_exercise_paths(cap_oracle, det_oracle):
    """The sequences hit kept fits, gate failures, error infos and buffer trimming."""

    for res in (cap_oracle, det_oracle):
        steps = [s for r in res.values() for s in r["steps"]]
        assert not any("exc" in s for s in steps)
        why = [s["info"]["why"] for s in steps]
        assert "" in why and any(w in ("auroc", "tpr_np") for w in why), why  # oracle names
        assert any(w.startswith("error") for w in why), why
    for k in CAP_KINDS:  # trimmed: fewer policy rows kept than the 4 refits added
        assert sum(len(r) for _, r in cap_oracle[f"{k}/main"]["buf"]["P"]) <= MAX_ROWS
    # mlpdet / knn reach a kept fit somewhere (so their prm / scores are compared)
    for k in ("mlpdet", "mlpdetsel", "knn", "knnsel", "pcaressel"):
        assert any(s["mon"] is not None for t in SEQS for s in cap_oracle[f"{k}/{t}"]["steps"]), k


def test_pcaressel_versions_differ():
    case = ev_case("pcaressel", "main", SEQS["main"], MAX_ROWS)
    r1, r2 = (_crypsis_ev(case, GATE, version=v, cal_fallback="capfix") for v in (1, 2))
    a1 = [s["info"].get("auroc") for s in r1["steps"]]
    a2 = [s["info"].get("auroc") for s in r2["steps"]]
    sc = [(s1["mon"]["scores"], s2["mon"]["scores"]) for s1, s2 in
          zip(r1["steps"], r2["steps"], strict=True) if s1["mon"] and s2["mon"]]
    assert a1 != a2 or any(not torch.equal(x, y) for x, y in sc), (a1, a2)


@pytest.mark.parametrize("kind", [k for k in nev.KINDS if k != "pcaressel"])
def test_version2_only_for_pcaressel(kind):
    case = ev_case(kind, "plain", NOEMPTY["plain"])
    s = case["steps"][0]
    buf = nev.EvDetBuffer()
    with pytest.raises(ValueError):
        nev.fit_evdet(buf, LAYER, "a", s["pol"], s["base"], s["cal"], GATE, name="v2",
                      kind=kind, mis_rows=s["mis"], version=2)
    assert not buf.cal[LAYER] and not buf.P[LAYER]  # rejected before touching the buffer


@pytest.mark.parametrize("kind", sev.KINDS)
@pytest.mark.parametrize("tag", ["plain", "empty_first"])
def test_evdet_default_matches_snapshot(kind, tag):
    """cal_fallback=None, version=1 = the snapshot, including its crash on an empty draw (the
    later kept fit raises in thr_by): same records / exception types step by step."""

    spec = (NOEMPTY | SEQS)[tag]
    case = ev_case(kind, tag, spec)
    acfg = importlib.import_module("next_chameleons.tica.adaptive").AdaptiveConfig(**CFG)
    o = run_ev(sev.fit_evdet, sev.EvDetBuffer, case, acfg)
    n = _crypsis_ev(case, GATE)
    _same_run(o, n)
    if tag == "empty_first":
        assert any("exc" in s for s in o["steps"]) or any(
            s["info"]["why"].startswith("error") for s in o["steps"])
