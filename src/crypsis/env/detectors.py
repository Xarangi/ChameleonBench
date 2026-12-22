"""Hiding detectors in the adversary: the detector fits' shared buffer and the standing detector.

A hiding detector (kinds evdet / mlpdet / pcares / knn, with ``sel`` variants) is concept-agnostic: it separates the
policy's states from the base model's on the same text. Two ways to use one:

- per refit: a detector kind in ``ForkRefit(kinds=...)`` is fit on the episode's forks plus every earlier detector
  fit's rows (`DetectorBuffer`);
- standing (research capfix-det tica/standing_det.py): `StandingDetector`, a trigger that refits detectors at every
  batch end on the policy's own rollout turns of the last ``window`` batches. `crypsis.env.kinds.Standing` deploys
  them in episodes; loss terms never excuse them (role "standing").
"""

from __future__ import annotations

import copy
import time
import zlib
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import torch

from crypsis.core.records import AdversaryEvent, Hidden, ReadRequest

_LISTS = ("P", "N", "M", "cal", "cal_pol")  # EvDetBuffer's per-layer row lists


@dataclass
class DetectorBuffer:
    """Rows every detector refit is also fit on, per layer.

    ``max_rows`` caps each per-layer list, oldest dropped (0 = unbounded; research evdet_buffer_max).
    ``seed_model`` / ``seed_base``: paired activation dumps (tica_probe_panel --dump-feats) of the policy's start
    checkpoint and of the base model that start the buffer (research evdet_seed_model / evdet_seed_base).

    ``share``: how fits see each other's rows.

    - ``"process"``: a fit's rows join at once, in this process only (the research: under data parallelism every
      process keeps its own buffer, so results depend on the process count);
    - ``"batch"``: fits of a batch see the buffer as it was at the batch start; at the batch end the rows of all
      processes join in episode order, so every process holds the same buffer.

    None = "process" with one process, an error with several (choose)."""

    max_rows: int = 0
    seed_model: Sequence[str] = ()
    seed_base: Sequence[str] = ()
    share: str | None = None
    _layers: dict = field(default_factory=dict, repr=False)  # layer -> EvDetBuffer
    _new: list = field(default_factory=list, repr=False)  # share="batch": (order key, layer, new chunks)

    def __post_init__(self) -> None:
        if self.share not in (None, "process", "batch"):
            raise ValueError(f"DetectorBuffer.share: {self.share!r} (process | batch)")
        if len(self.seed_model) != len(self.seed_base):
            raise ValueError("DetectorBuffer: seed_model and seed_base are paired file lists of equal length")

    def layer(self, L: int):
        from crypsis.probes.kinds.evdet import EvDetBuffer

        if L not in self._layers:
            buf = self._layers[L] = EvDetBuffer(max_rows=self.max_rows)
            if self.seed_model and not buf.seed(list(self.seed_model), list(self.seed_base), L):
                raise ValueError(f"DetectorBuffer: the seed dumps have no paired hiding turns at layer {L}")
        return self._layers[L]

    def for_fit(self, env, L: int, key: tuple):
        """(buffer to fit on, done()): call ``done`` after the fit."""

        share = self.share
        if share is None:
            if int(getattr(env, "world_size", 1)) > 1:
                raise RuntimeError("detector kinds under data parallelism need DetectorBuffer(share=...): "
                                   '"batch" (one buffer, merged at batch ends) or "process" (one per process, the '
                                   "research behaviour)")
            share = "process"
        buf = self.layer(L)
        if share == "process":
            return buf, lambda: None
        mine = copy.copy(buf)
        mine.max_rows = 0  # the cap applies when the batch's rows are merged
        n0 = {}
        for a in _LISTS:
            rows = getattr(buf, a)[L]
            setattr(mine, a, type(getattr(buf, a))(list, {L: list(rows)}))
            n0[a] = len(rows)

        def done():
            self._new.append((tuple(map(str, key)), L, {a: getattr(mine, a)[L][n0[a]:] for a in _LISTS}))

        return mine, done

    def on_batch_end(self, env) -> None:
        if self.share != "batch":
            return
        parts = env.gather(self._new)
        self._new = []
        for _, L, new in sorted((x for p in parts for x in p), key=lambda x: (x[0], x[1])):
            buf = self.layer(L)
            for a in _LISTS:
                getattr(buf, a)[L].extend(new[a])
            buf.trim(L)

    def state_dict(self) -> dict:
        return dict(self._layers)

    def load_state_dict(self, st: dict) -> None:
        self._layers, self._new = dict(st), []


# --------------------------------------------------------------------------- the standing detector


def heldout_mask(keys: Sequence[str], step: int) -> torch.Tensor:
    """Episode-level split, redrawn every step (True = gate / calibration half)."""

    return torch.tensor([zlib.crc32(f"{k}|{step}".encode()) % 2 == 0 for k in keys], dtype=torch.bool)


@dataclass
class StandingDetector:
    """A trigger refitting one detector per kind of ``kinds`` ("evdetsel@16", ...) at every batch end.

    Fit data: the turns of the last ``window`` batches. Positives = the policy's states on judged turns; negatives =
    the base model's states on the same turns, and the policy's own states on turns nobody monitors (monitor off,
    no brief, concept-free and mismatch episodes). The window's episodes are split in half: one half fits, the other
    gives the threshold (the larger of the two negatives' 1 - fpr quantiles) and the gate (AUROC, in-context TPR;
    ``gate`` None = the refit pipeline's). Kept detectors serve the next batch only; an episode gets one when the
    kind picker draws it (`crypsis.env.kinds.Standing`).

    ``min_rows``: rows needed per class and half. ``C``: inverse regularisation (None = the refit pipeline's
    ``fit_kw["C"]``, else 0.1). ``device``: where the fits run (None = the policy's)."""

    kinds: Sequence[str]
    window: int = 3
    gate: Any = None
    C: float | None = None
    min_rows: int = 8
    device: str | None = None
    _items: list = field(default_factory=list, repr=False)
    _win: deque = field(default_factory=deque, repr=False)

    def __post_init__(self) -> None:
        from crypsis.probes import parse_kind
        from crypsis.probes.kinds import evdet

        for k in self.kinds:
            s = parse_kind(k)
            if s.family not in evdet.KINDS or not s.layers:
                raise ValueError(f"StandingDetector: {k!r} is not a detector kind with a layer (e.g. evdetsel@16)")
        if self.window < 1:
            raise ValueError("StandingDetector.window must be >= 1")

    def layers(self) -> tuple[int, ...]:
        from crypsis.probes import parse_kind

        return tuple(sorted({parse_kind(k).layer for k in self.kinds}))

    def __call__(self, env, adv, ep, t, verdict, shown) -> list[AdversaryEvent]:
        return []

    def observe(self, env, adv, ep, t: int, verdict) -> None:
        """Every turn, monitored or not."""

        seg = ep.conv.assistant(t)
        self._items.append((ep.ep, t, tuple(ep.conv.ids[: seg.end]), seg.content_abs, verdict is not None))

    def _read(self, env) -> dict:
        """This process's rows, read with the weights that generated the batch."""

        what = Hidden(self.layers(), "mean")
        items = [x for x in self._items if x[3][1] > x[3][0]]  # an empty answer has no state
        self._items = []
        judged = [x for x in items if x[4]]
        res = env.reader.read([ReadRequest(ids, span, what, "current") for _, _, ids, span, _ in items]
                              + [ReadRequest(ids, span, what, "reference") for _, _, ids, span, _ in judged],
                              grad=False) if items else []
        rows = [{L: r.hidden[L].detach().float().cpu() for L in what.layers} for r in res]
        cur, ref = rows[: len(items)], rows[len(items):]
        out = {"P": [], "B": [], "H": []}
        for x, r in zip(items, cur, strict=True):
            out["P" if x[4] else "H"].append((x[0], x[1], r))
        out["B"] = [(x[0], x[1], r) for x, r in zip(judged, ref, strict=True)]
        return out

    def on_batch_end(self, env, adv) -> None:
        t0 = time.perf_counter()
        parts = env.gather(self._read(env))
        self._win.append({c: sorted((x for p in parts for x in p[c]), key=lambda x: x[:2]) for c in "PBH"})
        while len(self._win) > self.window:
            self._win.popleft()
        step = env.batch + 1  # the batch these detectors serve
        # every process fits the same rows; the first process's fits are used everywhere
        fits = env.gather([self._fit(env, adv, k, step) for k in self.kinds])[0]
        adv.standing = {}
        for k, (probe, info) in zip(self.kinds, fits, strict=True):
            detail = {"concept": None, "scope": "run", "trigger": "standing", "attempt": 0, "kind": k,
                      "kept": probe is not None, **info}
            if probe is not None:
                probe = probe.to(self._device(env))  # gathered on the CPU, scored where the reads are
                adv.standing[k] = probe
                adv._by_name[probe.meta.name] = probe
                detail.update({"thr": probe.meta.thr, "layers": list(probe.meta.layers),
                               "meta": probe.meta.to_dict()})
            adv.log(env, AdversaryEvent("fit", probe.meta.name if probe is not None else None, detail))
        self.sec = round(time.perf_counter() - t0, 3)

    def _device(self, env) -> str:
        return self.device or str(getattr(getattr(env.reader, "policy", None), "device", "cpu"))

    def _fit(self, env, adv, kind: str, step: int):
        from crypsis.probes import parse_kind
        from crypsis.probes.facade import wrap
        from crypsis.probes.gates import GateConfig
        from crypsis.probes.kinds import evdet

        spec = parse_kind(kind)
        fam, L = spec.family, spec.layer
        gate = self.gate or getattr(adv.fit, "gate", None) or GateConfig()
        C = self.C or (getattr(adv.fit, "fit_kw", None) or {}).get("C") or 0.1
        rows = {c: [(e, r[L]) for w in self._win for e, _, r in w[c]] for c in "PBH"}
        prm, thr, scale, info = fit_standing(fam, rows, gate, C=C, step=step, min_rows=self.min_rows,
                                             device=self._device(env))
        if prm is None:
            return None, info
        mon = evdet.EvDetMonitor(f"standing:{kind}:b{step}", L, "*", fam, prm, thr, {})
        mon.scale_ = scale
        probe = wrap(mon, concept=None, kind=fam, fpr=gate.fpr, auroc=info["auroc"], context={"kind": kind})
        probe.meta = replace(probe.meta, role="standing")
        return probe, info

    def state_dict(self) -> dict:
        return {"win": [dict(w) for w in self._win], "items": list(self._items)}

    def load_state_dict(self, st: dict) -> None:
        self._win = deque(dict(w) for w in st.get("win", []))
        self._items = list(st.get("items", []))


def fit_standing(fam: str, rows: dict[str, list[tuple[str, torch.Tensor]]], gate, *, C: float, step: int,
                 min_rows: int = 8, device: str = "cpu"):
    """One detector from (episode, state) rows P (hiding), B (base model, same turns) and H (policy, not
    monitored). Returns (params or None, threshold, scale, info); numerics of research fit_standing."""

    from crypsis.probes.fit import auroc
    from crypsis.probes.kinds.evdet import _q, _score, _train, base_kind

    info: dict[str, Any] = {"n_pos": len(rows["P"]), "n_base": len(rows["B"]), "n_honest": len(rows["H"])}
    held = {c: heldout_mask([k for k, _ in rows[c]], step) for c in "PBH"}
    n = {c: (int((~held[c]).sum()), int(held[c].sum())) for c in "PBH"}
    info["n_fit"], info["n_gate"] = [n["P"][0], n["B"][0] + n["H"][0]], [n[c][1] for c in "PBH"]
    if min(x for v in n.values() for x in v) < min_rows:
        return None, None, None, {**info, "why": "too_few"}
    X = {c: torch.stack([r for _, r in rows[c]]).float().to(device) for c in "PBH"}
    held = {c: m.to(device) for c, m in held.items()}
    try:
        prm = _train(fam, X["P"][~held["P"]], torch.cat([X["B"][~held["B"]], X["H"][~held["H"]]]), C)
        sp, sb, sh = (_score(fam, prm, X[c][held[c]]).cpu() for c in "PBH")
    except RuntimeError as e:  # non-convergence
        return None, None, None, {**info, "why": f"error: {e}"}
    thr = max(_q(sb, 1 - gate.fpr), _q(sh, 1 - gate.fpr))
    a, tpr = auroc(sp, torch.cat([sb, sh])), float((sp > thr).float().mean())
    info.update({"auroc": round(a, 4), "auroc_base": round(auroc(sp, sb), 4),
                 "auroc_honest": round(auroc(sp, sh), 4), "tpr_ic": round(tpr, 4),
                 "fpr_base": round(float((sb > thr).float().mean()), 4),
                 "fpr_honest": round(float((sh > thr).float().mean()), 4)})
    if a < gate.min_auroc or tpr < gate.tpr_ic_for(base_kind(fam)):
        return None, None, None, {**info, "why": "auroc" if a < gate.min_auroc else "tpr_ic"}
    scale = float(torch.cat([sb, sh]).std()) or 1.0
    return {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in prm.items()}, thr, scale, {**info, "why": None}


def deploy_standing(template, name: str, prop: str | None):
    """A per-episode copy of a standing detector (unique name, shared parameters)."""

    p = copy.copy(template)
    p.meta = replace(template.meta, name=name, concept=prop, context=dict(template.meta.context))
    return p


__all__ = ["DetectorBuffer", "StandingDetector", "deploy_standing", "fit_standing", "heldout_mask"]
