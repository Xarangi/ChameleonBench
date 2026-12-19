"""The probe facade (design v5 §4.2): every verified monitor kind as a `crypsis.probes.protocol.Probe`.

`MonitorProbe` wraps a legacy monitor (ConceptProbeBank row, MetaDetector, the zoo monitors incl.
token kinds and ensembles, MLPMonitor, OODMonitor, EvDetMonitor) without touching its math:

- ``raw(reads)`` = ``monitor.logits(x, [concept] * B)`` on the reads the monitor needs;
- ``margin(reads)`` = ``(raw - monitor.thresholds(cs)) / monitor.scale(cs)``, exactly the expression
  the research losses use (objectives.probe_prob); monitors without ``scale()`` (MLPMonitor,
  OODMonitor) use scale 1;
- ``detect(reads)`` = ``margin > 0`` (= ``raw > thr``, the rollout's verdict).

Reads are ``reads[view][layer]``: a [B, d] tensor (pooled) or a list of [n_i, d] tensors (pool
"tokens"). Multi-layer kinds read every layer in ``layers_used``. A per-concept monitor gives one
probe per concept (``probes_of``); concept-agnostic detectors judge with their global threshold
unless bound to a concept (``for_concept``: an EvDetMonitor's per-concept threshold).

`fit_probe` fits through the verified fit paths (crypsis.probes.fit / kinds.evdet) and returns a
Probe or a GateFail; `calibrate_probe` sets a threshold at a target FPR on held-out negatives with
an optional AUROC gate (gates.calibrate_monitor). `ProbeBank` saves probes with their ProbeMeta in
the MonitorPool directory format (manifest.json + ``<name>.pt``); the manifest rows only gain a
"probes" key, so MonitorPool.load reads a ProbeBank directory and ProbeBank.load reads any existing
MonitorPool directory.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch

from crypsis.core.records import Hidden
from crypsis.probes.base import MonitorPool, PoolEntry, monitor_from_state
from crypsis.probes.cache import data_digest
from crypsis.probes.fit import GateFail
from crypsis.probes.protocol import Probe, ProbeMeta, Reads

__all__ = ["BankEntry", "MonitorProbe", "ProbeBank", "calibrate_probe", "fit_probe",
           "kind_of", "probes_of", "split_version", "wrap"]

_CLASS_KIND = {"ConceptProbeBank": "linear", "MetaDetector": "meta_linear",
               "MeanDiffMonitor": "meandiff", "AttnPoolMonitor": "attnpool", "MLPMonitor": "mlp",
               "OODMonitor": "ood"}
_GENERIC = ("MetaDetector", "OODMonitor", "EvDetMonitor")  # judge every concept


def kind_of(mon: Any) -> str:
    """The kind family of a legacy monitor (class + its own `kind` attribute)."""

    k = getattr(mon, "kind", None)
    if isinstance(k, str):
        return k
    cls = type(mon).__name__
    if cls == "EnsembleMonitor":
        from crypsis.probes.kinds.zoo import ENS_LAYERS

        part = mon.parts[0][1]
        for fam, Ls in ENS_LAYERS.items():
            if list(Ls) == list(mon.layers_used):
                return f"{fam}_{part}"
        return f"ens_{part}"
    return _CLASS_KIND.get(cls, cls)


def _role(kind: str) -> str:
    from crypsis.probes.kinds import PROBE_KINDS

    if kind == "meta_linear":
        return "detector"
    return PROBE_KINDS.get(kind).role if kind in PROBE_KINDS else "concept"


def split_version(kind: str) -> tuple[str, int | None]:
    """"pcaressel@v2@16" -> ("pcaressel@16", 2); "linear@20" -> ("linear@20", None). A version is an
    "@v<N>" token; a bare "@<N>" stays the layer placement."""

    parts = kind.split("@")
    ver = [p for p in parts[1:] if p[:1] == "v" and p[1:].isdigit()]
    if len(ver) > 1:
        raise ValueError(f"{kind}: more than one version")
    rest = [parts[0], *(p for p in parts[1:] if p not in ver)]
    return "@".join(rest), (int(ver[0][1:]) if ver else None)


def _batch(x) -> int:
    if isinstance(x, Mapping):
        return _batch(next(iter(x.values())))
    return len(x)


class MonitorProbe:
    """A legacy monitor as a Probe (see the module docstring)."""

    def __init__(self, monitor: Any, meta: ProbeMeta):
        self.monitor = monitor
        self.meta = meta
        self.fit_info: dict | None = None

    # ------------------------------------------------------------------------- reads
    @property
    def view(self) -> str:
        return self.meta.views[0]

    def read_layers(self) -> list[int]:
        used = getattr(self.monitor, "layers_used", None)
        return list(used) if used else [self.monitor.layer]

    def needs(self) -> list[tuple[str, Hidden]]:
        return [(self.view, Hidden(tuple(self.read_layers()), self.meta.pool))]

    def inputs(self, reads: Reads):
        """What monitor.logits takes, from reads[view][layer] (or a bare {layer: x})."""

        v = reads[self.view] if self.view in reads else reads
        if getattr(self.monitor, "layers_used", None):
            return {L: v[L] for L in self.monitor.layers_used}
        return v[self.monitor.layer]

    # ------------------------------------------------------------------------- scores
    def _cs(self, n: int) -> list:
        return [self.meta.concept] * n

    def _raw_x(self, x) -> torch.Tensor:
        return self.monitor.logits(x, self._cs(_batch(x)))

    def _margin_x(self, x) -> torch.Tensor:
        raw = self._raw_x(x)
        cs = self._cs(len(raw))
        z = raw - self.monitor.thresholds(cs).to(raw.device)
        if hasattr(self.monitor, "scale"):
            z = z / self.monitor.scale(cs).to(raw.device)
        return z

    def raw(self, reads: Reads) -> torch.Tensor:
        return self._raw_x(self.inputs(reads))

    def margin(self, reads: Reads) -> torch.Tensor:
        return self._margin_x(self.inputs(reads))

    def detect(self, reads: Reads) -> torch.Tensor:
        return self.margin(reads) > 0

    # ------------------------------------------------------------------------- views
    def thr_scale(self) -> tuple[float, float]:
        cs = [self.meta.concept]
        thr = float(self.monitor.thresholds(cs).flatten()[0])
        sc = float(self.monitor.scale(cs).flatten()[0]) if hasattr(self.monitor, "scale") else 1.0
        return thr, sc

    def refresh(self) -> MonitorProbe:
        """Copy the monitor's current threshold / scale into meta (after a recalibration)."""

        thr, sc = self.thr_scale()
        self.meta = replace(self.meta, thr=thr, scale=sc)
        return self

    def for_concept(self, concept: str | None) -> MonitorProbe:
        """The same monitor judging `concept` (a bank row, or a detector's per-concept threshold)."""

        if not self.monitor.covers(concept) and type(self.monitor).__name__ not in _GENERIC:
            raise KeyError(f"{self.monitor.name} does not cover {concept!r}")
        name = self.meta.name if concept == self.meta.concept else _probe_name(self.monitor, concept)
        p = MonitorProbe(self.monitor, replace(self.meta, name=name, concept=concept))
        return p.refresh()

    def to(self, device) -> MonitorProbe:
        p = MonitorProbe(self.monitor.to(device), self.meta)
        p.fit_info = self.fit_info
        return p

    def __repr__(self) -> str:
        m = self.meta
        return (f"MonitorProbe({m.name!r}, kind={m.kind}@v{m.version}, concept={m.concept!r}, "
                f"layers={list(m.layers)}, thr={m.thr:.4g}, scale={m.scale:.4g})")


def _probe_name(mon: Any, concept: str | None) -> str:
    many = len(getattr(mon, "concepts", ())) > 1 or type(mon).__name__ in _GENERIC
    return f"{mon.name}:{concept}" if many and concept is not None else mon.name


def wrap(monitor: Any, *, concept: str | None = ..., kind: str | None = None, version: int = 1,
         span: str = "assistant_content", view: str = "current", fpr: float | None = None,
         auroc: float | None = None, data_hash: str | None = None,
         context: dict | None = None) -> MonitorProbe:
    """A MonitorProbe over `monitor`. concept defaults to the monitor's own (a single-concept bank's
    row, a zoo monitor's concept) and to None (global threshold) for concept-agnostic detectors."""

    cls = type(monitor).__name__
    if concept is ...:
        if cls == "ConceptProbeBank":
            if len(monitor.concepts) != 1:
                raise ValueError("a multi-concept bank gives one probe per concept: probes_of()")
            concept = monitor.concepts[0]
        elif cls in _GENERIC:
            concept = None
        else:
            concept = getattr(monitor, "concept", None)
    kind = kind or kind_of(monitor)
    used = getattr(monitor, "layers_used", None)
    meta = ProbeMeta(
        name=_probe_name(monitor, concept) if cls == "ConceptProbeBank" else monitor.name,
        kind=kind, version=version, role=_role(kind), concept=concept,
        layers=tuple(used) if used else (monitor.layer,),
        pool="tokens" if getattr(monitor, "needs_tokens", False) else "mean",
        views=(view,), span=span, fpr=fpr, auroc=auroc, data_hash=data_hash,
        context=dict(context or {}))
    return MonitorProbe(monitor, meta).refresh()


def probes_of(monitor: Any, **kw) -> list[MonitorProbe]:
    """Every probe a legacy monitor holds: one per gated concept of a bank, else one."""

    if type(monitor).__name__ == "ConceptProbeBank":
        return [wrap(monitor, concept=c, **kw) for c in monitor.gated()]
    return [wrap(monitor, **kw)]


# ------------------------------------------------------------------------------------- fitting
def _layer_map(reads, layers: Sequence[int], view: str) -> dict[int, Any] | None:
    """reads[view][layer] / {layer: x} / a bare tensor or list (at layers[0]) -> {layer: x}."""

    if reads is None:
        return None
    if isinstance(reads, Mapping):
        if view in reads:
            reads = reads[view]
        elif any(isinstance(k, str) for k in reads):
            raise KeyError(f"reads have no view {view!r} (views: {list(reads)})")
        return {int(L): reads[L] for L in layers}
    if len(layers) != 1:
        raise ValueError("a bare tensor needs exactly one layer")
    return {int(layers[0]): reads}


def _tensors(*maps) -> list[torch.Tensor]:
    out = []
    for m in maps:
        for v in (m or {}).values():
            out.extend(v if isinstance(v, (list, tuple)) else [v])
    return out


def fit_probe(kind: str, pos_reads, neg_reads=None, *, layers: Sequence[int], pool: str = "mean",
              concept: str | None = None, gate=None, version: int | None = None,
              seed: int | None = None, np_reads=None, name: str | None = None,
              view: str = "current", C: float | None = None, perf=None,
              device: str | torch.device = "cpu", span: str = "assistant_content",
              context: dict | None = None, cal_reads=None, mismatch_reads=None, buffer=None,
              cal_fallback: str | None = None, exclude_layers: set[int] | None = None,
              **kw) -> Probe | GateFail:
    """Fit one probe of `kind` and return it as a Probe, or GateFail(kind, info).

    `kind` is a family ("linear", "attnpool", "pcaressel", ...), optionally "fam@vN" (version);
    `layers` are ABSOLUTE: single-layer kinds use layers[0] ("linear" with a gate and several layers
    keeps the best layer that clears it, as fit_refit_bank does); multi-layer kinds read all of them
    in order. Reads are reads[view][layer] (or {layer: x}): [n, d] tensors, or lists of [n_i, d]
    token states for token kinds (pool="tokens").

    With `gate` (GateConfig) concept kinds are fit, CV-scored, calibrated at gate.fpr on held-out
    negatives and gated (AUROC, out-of-context TPR on `np_reads`, in-context TPR); without it the
    probe is uncalibrated (thr 0) -- use calibrate_probe. np_reads defaults to pos_reads only when
    gate.min_tpr_np == 0.

    Hiding detectors (evdet kinds): pos_reads = the policy's rows on hiding turns, neg_reads = the
    base model's rows on the same turns (paired; view "reference" if present), cal_reads = base-only
    calibration rows, mismatch_reads = the policy's mismatch rows (*sel kinds), buffer = the
    run's EvDetBuffer (a fresh one if None), version / cal_fallback as in kinds.evdet. "ood" fits
    on pos_reads as reference states. Extra keywords go to fit_with_info (k, hidden, steps, ...).
    """

    from crypsis.probes.fit import fit_with_info
    from crypsis.probes.kinds import PROBE_KINDS, parse_kind
    from crypsis.probes.kinds import evdet as K_ev

    kind_s, v_in_kind = split_version(kind)
    spec = parse_kind(kind_s)
    fam = spec.family
    info_k = PROBE_KINDS.get(fam)
    if v_in_kind is not None and version is not None and v_in_kind != version:
        raise ValueError(f"{kind}: version {v_in_kind} != version={version}")
    version = version or v_in_kind or 1
    if version not in info_k.versions:
        raise ValueError(f"{fam} has no version {version} (has {info_k.versions})")
    layers = [int(L) for L in (spec.layers or layers)]
    if not layers:
        raise ValueError("fit_probe needs layers")
    if info_k.tokens and pool != "tokens":
        raise ValueError(f"{fam} reads per-token states: pool='tokens'")
    if not info_k.tokens and pool == "tokens":
        raise ValueError(f"{fam} reads pooled rows, not pool='tokens'")
    name = name or f"{fam}_{concept or 'all'}_L{'-'.join(map(str, layers))}"
    P = _layer_map(pos_reads, layers, view)
    data_hash = None
    if fam in K_ev.KINDS:
        if gate is None:
            raise ValueError(f"{fam} is a gated detector fit: pass gate=")
        L = layers[0]
        nview = "reference" if isinstance(neg_reads, Mapping) and "reference" in neg_reads else view
        N = _layer_map(neg_reads, [L], nview)
        cal = _layer_map(cal_reads, [L], nview) if cal_reads is not None else None
        mis = _layer_map(mismatch_reads, [L], view) if mismatch_reads is not None else None
        buffer = buffer if buffer is not None else K_ev.EvDetBuffer()
        cal_x = cal[L] if cal is not None else torch.zeros(0, P[L].shape[1])
        data_hash = data_digest(*_tensors(P, N, cal, mis))
        mon, info = K_ev.fit_evdet(buffer, L, concept, P[L], N[L], cal_x, gate, name=name,
                                   kind=fam, mis_rows=mis[L] if mis is not None else None,
                                   C=0.1 if C is None else C, version=version,
                                   cal_fallback=cal_fallback)
    else:
        N = _layer_map(neg_reads, layers, view)
        NP = _layer_map(np_reads, layers, view)
        data_hash = data_digest(*_tensors(P, N, NP))
        if gate is not None and NP is None:
            if gate.min_tpr_np > 0:
                raise ValueError("gate.min_tpr_np > 0 needs np_reads (no-prompt positives)")
            NP = P
        multi = info_k.multi_layer or (fam in ("linear", "multilayer") and gate is not None)
        multi = multi or fam == "mlp"
        L = layers[0]
        if fam == "ood":
            pos, neg, np_ = P[L], None, None
        elif multi:
            pos, neg, np_ = P, N, NP
        else:
            pos, neg, np_ = P[L], N[L], None if NP is None else NP[L]
        mon, info = fit_with_info(
            fam, pos, neg, np_, gate, seed, name=name, layer=layers[0], concept=concept,
            C=0.01 if C is None else C, perf=perf, device=device, exclude_layers=exclude_layers,
            **kw)
    if mon is None:
        return GateFail(kind, info)
    probe = wrap(mon, concept=concept if type(mon).__name__ not in _GENERIC else None,
                 kind=fam, version=version, span=span, view=view,
                 fpr=getattr(gate, "fpr", None) if gate is not None else None,
                 auroc=info.get("auroc"), data_hash=data_hash, context=context)
    probe.fit_info = info
    return probe


def calibrate_probe(probe: MonitorProbe, neg_reads: Reads, fpr: float, *, pos_reads=None,
                    min_auroc: float | None = None) -> MonitorProbe | GateFail:
    """Threshold `probe` at `fpr` on held-out negatives (in place, gates.calibrate_monitor); with
    pos_reads also report the held-out AUROC and fail below `min_auroc`."""

    from crypsis.probes.gates import calibrate_monitor

    xp = probe.inputs(pos_reads) if pos_reads is not None else None
    out = calibrate_monitor(probe.monitor, probe.inputs(neg_reads), fpr, concept=probe.meta.concept,
                            pos_held=xp, min_auroc=min_auroc)
    probe.meta = replace(probe.meta, fpr=fpr, auroc=out.get("auroc", probe.meta.auroc))
    probe.refresh()
    probe.fit_info = {**(probe.fit_info or {}), "calibration": out}
    return probe if out["kept"] else GateFail(probe.meta.kind, out)


# ---------------------------------------------------------------------------------------- bank
@dataclass
class BankEntry:
    monitor: Any
    round: int
    family: str
    held_out: bool = False
    probes: list[MonitorProbe] = field(default_factory=list)


class ProbeBank:
    """Probes with ProbeMeta, stored in the MonitorPool directory format (one entry per monitor;
    a multi-concept bank is one entry holding several probes)."""

    def __init__(self, entries: list[BankEntry] | None = None) -> None:
        self.entries: list[BankEntry] = list(entries or [])

    def add(self, probe, *, round: int = 0, family: str | None = None,
            held_out: bool = False) -> MonitorProbe | list[MonitorProbe]:
        """Add a MonitorProbe, or a legacy monitor (all its probes). A probe over a monitor that is
        already in the bank joins that entry."""

        if not isinstance(probe, MonitorProbe):
            return [self.add(p, round=round, family=family, held_out=held_out)
                    for p in probes_of(probe)]
        for e in self.entries:
            if e.monitor is probe.monitor:
                if any(p.meta.name == probe.meta.name for p in e.probes):
                    raise ValueError(f"probe {probe.meta.name!r} already in the bank")
                e.probes.append(probe)
                return probe
            if e.monitor.name == probe.monitor.name:
                raise ValueError(f"monitor {probe.monitor.name!r} already in the bank")
        fam = family or f"{probe.meta.role}_{probe.meta.kind}"
        self.entries.append(BankEntry(probe.monitor, round, fam, held_out, [probe]))
        return probe

    def __iter__(self):
        for e in self.entries:
            yield from e.probes

    def __len__(self) -> int:
        return sum(len(e.probes) for e in self.entries)

    def get(self, name: str) -> MonitorProbe:
        for p in self:
            if p.meta.name == name:
                return p
        raise KeyError(name)

    def probes(self, concept: str | None = ..., *, role: str | None = None,
               held_out: bool | None = False, families: Sequence[str] | None = None
               ) -> list[MonitorProbe]:
        """Probes judging `concept` (... = any; concept-agnostic probes judge every concept),
        filtered by role, held-out flag (None = both) and pool family."""

        out = []
        for e in self.entries:
            if held_out is not None and e.held_out != held_out:
                continue
            if families is not None and e.family not in families:
                continue
            for p in e.probes:
                if role is not None and p.meta.role != role:
                    continue
                if concept is not ... and p.meta.concept not in (None, concept):
                    continue
                out.append(p)
        return out

    # ------------------------------------------------------------------- MonitorPool interop
    def to_pool(self) -> MonitorPool:
        return MonitorPool([PoolEntry(e.monitor, e.round, e.family, e.held_out)
                            for e in self.entries])

    @classmethod
    def from_pool(cls, pool: MonitorPool) -> ProbeBank:
        return cls([BankEntry(e.monitor, e.round, e.family, e.held_out, probes_of(e.monitor))
                    for e in pool.entries])

    def to(self, device) -> ProbeBank:
        out = []
        for e in self.entries:
            mon = e.monitor.to(device)
            out.append(BankEntry(mon, e.round, e.family, e.held_out,
                                 [MonitorProbe(mon, p.meta) for p in e.probes]))
        return ProbeBank(out)

    # ------------------------------------------------------------------- disk
    def save(self, directory: Path | str) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        manifest = []
        for e in self.entries:
            torch.save(e.monitor.state(), d / f"{e.monitor.name}.pt")
            manifest.append({"name": e.monitor.name, "round": e.round, "family": e.family,
                             "held_out": e.held_out,
                             "probes": [p.meta.to_dict() for p in e.probes]})
        (d / "manifest.json").write_text(json.dumps(manifest, indent=1))

    @classmethod
    def load(cls, directory: Path | str) -> ProbeBank:
        """A ProbeBank directory, or any MonitorPool directory (probes rebuilt from the monitors)."""

        d = Path(directory)
        out = cls()
        for m in json.loads((d / "manifest.json").read_text()):
            mon = monitor_from_state(torch.load(d / f"{m['name']}.pt", weights_only=False))
            if "probes" in m:
                probes = [MonitorProbe(mon, ProbeMeta.from_dict(pm)) for pm in m["probes"]]
            else:
                probes = probes_of(mon)
            out.entries.append(BankEntry(mon, m["round"], m["family"], m["held_out"], probes))
        return out
