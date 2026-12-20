"""Probe kinds: the PROBE_KINDS registry (kind family name -> KindInfo), kind-string parsing and
the state loaders MonitorPool uses.

Kind names are the snapshot's: "linear", "mlp", "ood", every probe_zoo kind (ZOO_KINDS, MCK_KINDS)
and the hiding detectors (evdet KINDS). A kind string is "fam", "fam@L" (L an absolute layer),
"fam@vN" (behaviour version) or "fam@vN@L" (kinds.spec).

Adding a kind: implement its monitor + fit in the module named by KindInfo.module and register it
here (one `PROBE_KINDS.register` call); fit_probe / fit_with_info dispatch on KindInfo alone.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from crypsis.core.registry import Registry
from crypsis.probes.kinds import evdet, linear, mlp, ood, zoo
from crypsis.probes.kinds.spec import KindSpec, parse_kind_string, split_kind, split_version


@dataclass(frozen=True)
class KindInfo:
    """What a kind family is: where its fit lives and how it reads activations.

    module: crypsis.probes.kinds.<module> holds the monitor and its fit ("linear", "mlp", "ood",
    "zoo", "evdet"; fit_with_info / fit_probe dispatch on it). multi_layer: reads every layer of
    its layer set ({layer: x} inputs). tokens: needs per-token states, not pooled rows. role:
    "concept" (finds the property) or "detector" (finds hiding / anomaly). generic: judges every
    concept with one score (a concept-agnostic detector). needs_gate: the fit calibrates on a
    held-out split, so it must be gated. versions: behaviour versions (1 = default)."""

    name: str
    module: str
    multi_layer: bool = False
    tokens: bool = False
    role: str = "concept"
    generic: bool = False
    needs_gate: bool = False
    versions: tuple[int, ...] = (1,)


PROBE_KINDS: Registry[KindInfo] = Registry("probe kind")

PROBE_KINDS.register("linear", KindInfo("linear", "linear"))
PROBE_KINDS.register("mlp", KindInfo("mlp", "mlp", needs_gate=True))
PROBE_KINDS.register("ood", KindInfo("ood", "ood", role="detector", generic=True))
for _k in dict.fromkeys((*zoo.ZOO_KINDS, *zoo.MCK_KINDS)):
    PROBE_KINDS.register(_k, KindInfo(
        _k, "zoo", multi_layer=_k in zoo.ENS_KINDS or _k in zoo.TOKENS_ENS,
        tokens=_k in zoo.ALL_TOKEN_KINDS or _k in zoo.MCK_KINDS))
for _k in evdet.KINDS:
    PROBE_KINDS.register(_k, KindInfo(_k, "evdet", role="detector", generic=True, needs_gate=True,
                                      versions=evdet.KIND_VERSIONS[_k]))


def parse_kind(kind: str) -> KindSpec:
    """"maxpool@24" -> KindSpec("maxpool", (24,)); "pcaressel@v2@16" -> KindSpec("pcaressel",
    (16,), 2); "linear" -> KindSpec("linear"). Raises ValueError for a malformed string or a
    version the family does not have, KeyError for an unregistered family."""

    spec = parse_kind_string(kind)
    info = PROBE_KINDS.get(spec.family)
    if spec.version is not None and spec.version not in info.versions:
        raise ValueError(f"{spec.family} has no version {spec.version} (has {info.versions})")
    return spec


def _zoo_state(st: dict):
    return st["monitor"]


STATE_LOADERS: dict[str, Callable[[dict], object]] = {
    "concept": linear.ConceptProbeBank.from_state,
    "meta": linear.MetaDetector.from_state,
    "zoo": _zoo_state,
}

__all__ = ["PROBE_KINDS", "STATE_LOADERS", "KindInfo", "KindSpec", "evdet", "linear", "mlp", "ood",
           "parse_kind", "parse_kind_string", "split_kind", "split_version", "zoo"]
