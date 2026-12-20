"""Gate and speed settings for gated fits, plus the zoo CV gate (gate_fit / gate_fit_many).

GateConfig holds what decides whether a refit becomes a monitor (the snapshot's refit_min_auroc,
refit_min_tpr_np, refit_min_tpr_ic, refit_fpr, refit_cv_folds). FitPerf holds the speed-only fit
switches (refit_batched_fits, refit_batched_logistic, refit_batched_rlobf, refit_rlobf_prepad):
they never change a gate decision and change fitted values only by float reassociation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from crypsis.probes.base import n_rows
from crypsis.probes.fit import auroc, normal_quantile, quantile_threshold
from crypsis.probes.kinds.zoo import gate_fit, gate_fit_many

__all__ = ["FitPerf", "GateConfig", "calibrate_monitor", "gate_fit", "gate_fit_many"]


@dataclass(frozen=True)
class GateConfig:
    """Refit gate: held-out AUROC, out-of-context TPR (no-prompt rows) and in-context TPR (0 =
    off) at the `fpr` threshold; `cv_folds` out-of-fold positives (zoo kinds: max(2, cv_folds or
    5); linear: CV only when cv_folds >= 2).

    min_tpr_ic_by_kind: per-kind override of min_tpr_ic for the hiding detectors, keyed by base kind
    (capfix detector_min_tpr_ic, e.g. {"knn": 0.5}; empty = min_tpr_ic for every kind).
    log_fpr_split: zoo gates also log fpr_split / n_cal (detrace _fpr_split; log only)."""

    min_auroc: float = 0.95
    min_tpr_np: float = 0.8
    min_tpr_ic: float = 0.0
    fpr: float = 0.01
    cv_folds: int = 0
    min_tpr_ic_by_kind: dict = field(default_factory=dict, hash=False)
    log_fpr_split: bool = False

    def tpr_ic_for(self, base_kind: str) -> float:
        return self.min_tpr_ic_by_kind.get(base_kind, self.min_tpr_ic)

    @classmethod
    def from_refit(cls, cfg) -> GateConfig:
        """From any object with the snapshot's refit_* fields (AdaptiveConfig)."""

        return cls(min_auroc=cfg.refit_min_auroc, min_tpr_np=cfg.refit_min_tpr_np,
                   min_tpr_ic=getattr(cfg, "refit_min_tpr_ic", 0.0), fpr=cfg.refit_fpr,
                   cv_folds=getattr(cfg, "refit_cv_folds", 0),
                   min_tpr_ic_by_kind=dict(getattr(cfg, "detector_min_tpr_ic", None) or {}),
                   log_fpr_split=bool(getattr(cfg, "refit_log_fpr_split", False)))


@dataclass(frozen=True)
class FitPerf:
    """Speed-only fit switches (batched CV folds, Newton logistic, stacked rlobf, prepad)."""

    batched_fits: bool = False
    batched_logistic: bool = False
    batched_rlobf: bool = False
    rlobf_prepad: bool = False

    @classmethod
    def from_refit(cls, cfg) -> FitPerf:
        return cls(batched_fits=getattr(cfg, "refit_batched_fits", False),
                   batched_logistic=getattr(cfg, "refit_batched_logistic", False),
                   batched_rlobf=getattr(cfg, "refit_batched_rlobf", False),
                   rlobf_prepad=getattr(cfg, "refit_rlobf_prepad", False))


def calibrate_monitor(mon, neg_held, fpr: float, *, concept: str | None = None, pos_held=None,
                      min_auroc: float | None = None) -> dict:
    """Calibrate any monitor at `fpr` on held-out negatives, in place, the way its own gated fit
    does, and report {"thr", "scale", "auroc"?, "tpr"?, "kept"}:

    - zoo monitors (ScalarMonitor): thr = (1 - fpr) quantile, scale_ = SD of the negative scores
      floored at 1e-3 (gate_fit's rule);
    - monitors with per-concept thresholds (EvDetMonitor): with `concept`, only that concept's
      threshold thr_by[concept] is set (the global thr / scale_ judge every other concept); with
      concept None, the global thr and scale_ as above;
    - ConceptProbeBank row `concept` / MetaDetector: thr, zero = mean negative score, hundred =
      mean positive score (if pos_held), meta["z"] = z_{1-fpr} (fit_refit_bank / fit_meta_detector);
      a multi-concept bank keeps its shared z, so `fpr` must match it;
    - MLPMonitor / OODMonitor: thr only.

    Tensors are replaced, never written in place, so a bank sharing tensors with this one (a
    shallow copy) is unaffected. With pos_held the held-out AUROC (and TPR at thr) is reported;
    `kept` is False if it is below min_auroc."""

    from crypsis.probes.base import Z_1PCT
    from crypsis.probes.kinds.linear import ConceptProbeBank, MetaDetector

    def scores(x):
        with torch.no_grad():
            return mon.logits(x, [concept] * n_rows(x)).detach().float().cpu()

    sn = scores(neg_held)
    thr = float(quantile_threshold(sn, fpr))
    z = normal_quantile(1.0 - fpr)
    sp = scores(pos_held) if pos_held is not None else None
    if isinstance(mon, ConceptProbeBank):
        r = mon.concepts.index(concept)
        if len(mon.concepts) > 1 and abs(mon.meta.get("z", Z_1PCT) - z) > 1e-3:
            raise ValueError("a multi-concept bank shares one z: calibrate at its fpr")

        def put(t, v):
            t = t.clone()
            t[r] = v
            return t

        mon.thr = put(mon.thr, thr)
        mon.zero = put(mon.zero, float(sn.mean()))
        if sp is not None:
            mon.hundred = put(mon.hundred, float(sp.mean()))
        if len(mon.concepts) == 1:
            mon.meta = {**mon.meta, "z": z}
        scale = float(mon.scale([concept])[0])
    elif isinstance(mon, MetaDetector):
        mon.thr, mon.zero = thr, float(sn.mean())
        if sp is not None:
            mon.hundred = float(sp.mean())
        mon.meta = {**mon.meta, "z": z}
        scale = float(mon.scale([None])[0])
    elif hasattr(mon, "thr_by") and concept is not None:
        mon.thr_by = {**mon.thr_by, concept: thr}
        scale = float(mon.scale_)
    elif hasattr(mon, "scale_"):
        mon.thr = thr
        mon.scale_ = max(float(sn.std()), 1e-3)
        scale = mon.scale_
    else:
        mon.thr, scale = thr, 1.0
    out = {"thr": thr, "scale": scale, "kept": True}
    if sp is not None:
        out["auroc"] = auroc(sp, sn)
        out["tpr"] = float((sp > thr).float().mean())
        if min_auroc is not None and not out["auroc"] >= min_auroc:
            out["kept"] = False
    return out
