"""The Monitor protocol and the state format of a saved monitor.

A monitor scores activations read at ABSOLUTE layer indices (`layer`, plus `layers_used` for
multi-layer kinds) and carries its own calibration on the raw-logit scale: `thresholds` (fixed-FPR
threshold), `normalize` (0-100 display score) and `scale` (the negative-score spread, so training
losses use (raw - thr) / scale and stay off the sigmoid's flat tails).

A bank directory (`crypsis.probes.facade.ProbeBank`) holds one `<name>.pt` per monitor with its `state()`, as the research
code's MonitorPool wrote it, so old banks load unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import torch

Z_1PCT = 2.3263  # standard-normal 99th percentile: thr - zero = Z_1PCT * sd for 1%-FPR monitors


@runtime_checkable
class Monitor(Protocol):
    """What the rollout, the defender and the losses need from a probe."""

    name: str
    layer: int

    def logits(self, pooled: Any, concepts: Sequence[str | None]) -> torch.Tensor:
        """Activations at self.layer (or {layer: ...} / per-token lists) -> raw logits [n]."""
        ...

    def thresholds(self, concepts: Sequence[str | None]) -> torch.Tensor: ...

    def normalize(self, logits: torch.Tensor, concepts: Sequence[str | None]) -> torch.Tensor: ...

    def covers(self, concept: str | None) -> bool: ...

    def scale(self, concepts: Sequence[str | None]) -> torch.Tensor: ...


def n_rows(x: Any) -> int:
    """Batch size of a monitor input: [n, d] rows, n per-token tensors, or {layer: either}."""

    if isinstance(x, Mapping):
        return n_rows(next(iter(x.values())))
    return len(x)


def monitor_layers(mon: Any) -> list[int]:
    """Every absolute layer `mon` reads."""

    return sorted({mon.layer, *(getattr(mon, "layers_used", None) or [])})


class ScalarMonitor:
    """Base of the single-concept zoo monitors: one scalar threshold `thr` and calibration scale
    `scale_` (the SD of held-out negative scores; p = sigmoid((s - thr) / scale)). Subclasses set
    name / layer / concept and implement logits() and to() (which returns an independent copy:
    state() saves it, so it must never move or alias the live monitor's tensors / modules).

    Class attributes: `kind` (the kind family, if fixed by the class), `generic` (True: one score
    judges every concept, e.g. the hiding detectors)."""

    generic = False
    needs_tokens = False
    layers_used: list[int] | None = None
    scale_: float = 1.0

    def scale(self, concepts=None):
        return torch.tensor([self.scale_])

    def _keep(self, new):  # .to() copies keep the calibration scale
        new.scale_ = self.scale_
        return new

    def covers(self, concept) -> bool:
        return concept == self.concept

    def thresholds(self, concepts=None):
        return torch.tensor([self.thr])

    def normalize(self, t, concepts=None):
        return t

    def state(self) -> dict:
        """A "zoo" state: the CPU copy of the monitor itself (torch.save pickles it). crypsis adds
        it so every kind round-trips through MonitorPool; the snapshot could only save concept /
        meta monitors."""

        return {"kind": "zoo", "cls": type(self).__name__, "monitor": self.to("cpu")}


def monitor_from_state(st: dict):
    """A monitor from its `state()` dict (the snapshot's "concept" / "meta" states, plus the
    "zoo" states crypsis adds for every other kind)."""

    from crypsis.probes.kinds import PROBE_KINDS, STATE_LOADERS

    kind = st["kind"]
    loader = STATE_LOADERS.get(kind) or (PROBE_KINDS.get(kind).load if kind in PROBE_KINDS else None)
    if loader is None:
        raise ValueError(f"unknown monitor kind {kind!r}")
    return loader(st)


def monitor_state(mon: Any) -> dict:
    """What a bank writes for a monitor: its ``state()``, else the pickled object."""

    return mon.state() if hasattr(mon, "state") else {"kind": "zoo", "monitor": mon}


# ------------------------------------------------------------------------------------------ pool


# pool families that are never an episode monitor, selectivity readout or sampled monitor
AUX_FAMILIES = ("panel", "turn0_panel")


def _is_concept_bank(mon: Any) -> bool:
    from crypsis.probes.kinds.linear import ConceptProbeBank

    return isinstance(mon, ConceptProbeBank)
