"""The probe-kind registry's types: `KindInfo` (what a kind is and how it is fit and loaded), `FitRequest` (what a
fit gets) and `KindRegistry` (lookup by name or import path).

A new kind needs no change to the package. Write a fit and a `KindInfo` in your own module and use the import path as
the kind, in Python or YAML (``"my_pkg.probes.CENTROID@16"``)::

    def fit(req):                                   # req: FitRequest
        mon = Centroid(req.name, req.layers[0], req.concept, req.pos.mean(0), ...)   # the monitor interface below
        ok = auroc(...) >= req.gate.min_auroc
        return (mon if ok else None), {"auroc": ..., "tpr_ic": ..., "why": None}

    CENTROID = KindInfo("my_pkg.probes.CENTROID", fit=fit)

A monitor has ``name``, ``layer`` (or ``layers_used``), ``concept``, ``thr``, ``logits(x, concepts)``,
``thresholds(concepts)`` and ``to(device)``, optionally ``scale(concepts)``. It is saved by pickling, or through
``state()`` (a dict with ``"kind"`` = the kind's name) and ``KindInfo.load``.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from crypsis.core.registry import Registry


@dataclass
class FitRequest:
    """``pos`` / ``neg`` / ``np_pos`` (no-prompt positives): the rows at ``layers[0]``, or {layer: rows} for kinds
    with ``layer_maps``; rows are [n, d], or a list of [n_i, d] token states for token kinds. ``gate`` None = return
    the monitor uncalibrated. Paired (hiding-detector) kinds also get ``cal``, ``mismatch``, ``buffer`` and
    ``cal_fallback`` (`crypsis.probes.facade.fit_probe`). ``options``: the caller's extra keywords."""

    kind: str
    pos: Any
    neg: Any = None
    np_pos: Any = None
    gate: Any = None
    name: str = ""
    layers: tuple[int, ...] = ()
    concept: str | None = None
    C: float = 0.01
    version: int = 1
    seed: int | None = None
    perf: Any = None
    device: Any = "cpu"
    exclude_layers: set[int] | None = None
    cal: Any = None
    mismatch: Any = None
    buffer: Any = None
    cal_fallback: str | None = None
    options: dict = field(default_factory=dict)


@dataclass(frozen=True)
class KindInfo:
    """fit: ``fit(FitRequest) -> (monitor or None, info)``. load: ``load(state) -> monitor`` for monitors saved through
    ``state()``. multi_layer: reads every layer of its layer set (``layer_set``, or the fit pipeline's
    ``depth_layers[name]``). layer_maps: the fit takes {layer: rows} (always for multi-layer kinds). tokens: per-token
    states, not pooled rows. role: "concept" (finds the property) or "detector" (finds hiding / anomaly). generic: one
    score judges every concept. paired: a hiding detector, fit on the policy's rows against the base model's on the same
    turns; mismatch: it also needs the policy's rows on other concepts. needs_gate: cannot be fit without a gate.
    versions: behaviour versions (1 = default). C: default inverse regularisation. fpr: threshold target of an ungated
    fit that calibrates itself."""

    name: str
    fit: Callable[[FitRequest], tuple[Any, dict]] | None = None
    load: Callable[[dict], Any] | None = None
    multi_layer: bool = False
    layer_set: tuple[int, ...] = ()
    layer_maps: bool = False
    tokens: bool = False
    role: str = "concept"
    generic: bool = False
    paired: bool = False
    mismatch: bool = False
    needs_gate: bool = False
    versions: tuple[int, ...] = (1,)
    C: float = 0.01
    fpr: float | None = None


class KindRegistry(Registry[KindInfo]):
    """Kinds by name; a dotted name is the import path of a `KindInfo`."""

    def get(self, key: str) -> KindInfo:
        if key not in self._items and "." in str(key):
            mod, _, attr = str(key).rpartition(".")
            try:
                info = getattr(importlib.import_module(mod), attr)
            except (ImportError, AttributeError) as e:
                raise KeyError(f"probe kind {key!r}: cannot import it ({e})") from e
            if not isinstance(info, KindInfo):
                raise KeyError(f"probe kind {key!r} is a {type(info).__name__}, not a KindInfo")
            if info.name != key:
                raise KeyError(f"probe kind {key!r}: its KindInfo is named {info.name!r}; name it by its import path")
            self._items[key] = info
        return super().get(key)

    def __contains__(self, key: object) -> bool:
        if key in self._items:
            return True
        if not isinstance(key, str) or "." not in key:
            return False
        try:
            self.get(key)
        except KeyError:
            return False
        return True


__all__ = ["FitRequest", "KindInfo", "KindRegistry"]
