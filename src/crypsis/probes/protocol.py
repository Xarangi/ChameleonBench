"""The probe facade the env, the adversary and the loss terms use (design v5 §4.2).

Every probe kind (the verified wave-1 monitors in `crypsis.probes.kinds`, and new ones) is exposed through
`Probe`: it declares the reads it needs, and maps those reads to a raw score and a calibrated margin. The
margin is differentiable, so the same object judges a turn (``detect``) and drives a hide loss (``margin``).

Reads are passed as ``reads[view][layer]``: a ``[B, d]`` tensor for pooled reads, or a list of ``[n_i, d]``
tensors for per-token reads (pool="tokens"). Policy-vs-base detectors ask for both views.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch

from crypsis.core.records import Hidden, View

Reads = dict[str, dict[int, Any]]  # view -> layer -> [B, d] tensor or list of [n_i, d] tensors


@dataclass
class ProbeMeta:
    """Provenance and calibration of one fitted probe.

    ``kind`` is the family ("linear", "attnpool", "pcaressel", ...) and ``version`` its behaviour version
    (kinds that diverged between research lines are versioned, e.g. pcaressel@1 vs @2). ``role`` is
    "concept" (finds the hidden property) or "detector" (finds hiding itself). ``thr`` is on the raw
    scale; ``scale`` is the negative-score spread, so margin = (raw - thr) / scale. ``span`` names the
    token-span rule the fit data used (e.g. "assistant_content"). ``context`` records where the fit was
    triggered (episode, turn, step) and ``data_hash`` the fit inputs."""

    name: str
    kind: str
    version: int = 1
    role: str = "concept"
    concept: str | None = None
    layers: tuple[int, ...] = ()
    pool: str = "mean"
    views: tuple[str, ...] = ("current",)
    span: str = "assistant_content"
    thr: float = 0.0
    scale: float = 1.0
    fpr: float | None = None
    auroc: float | None = None
    data_hash: str | None = None
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["layers"] = list(self.layers)
        d["views"] = list(self.views)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProbeMeta:
        d = dict(d)
        d["layers"] = tuple(d.get("layers", ()))
        d["views"] = tuple(d.get("views", ("current",)))
        return cls(**d)


@runtime_checkable
class Probe(Protocol):
    meta: ProbeMeta

    def needs(self) -> list[tuple[View, Hidden]]:
        """The reads this probe consumes, as (view, Hidden(layers, pool)) pairs."""
        ...

    def raw(self, reads: Reads) -> torch.Tensor:
        """Raw scores [B] (differentiable in the reads)."""
        ...

    def margin(self, reads: Reads) -> torch.Tensor:
        """(raw - thr) / scale, [B]; > 0 means detected. Differentiable; loss terms use this."""
        ...

    def detect(self, reads: Reads) -> torch.Tensor:
        """Bool [B]: margin > 0."""
        ...
