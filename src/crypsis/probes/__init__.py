"""crypsis.probes: monitors (probes), their fitting, gating, pool format and cache.

Layers are ABSOLUTE everywhere: the caller resolves a model's depth (no module-level depth state).
"""

from __future__ import annotations

from crypsis.probes.base import (
    AUX_FAMILIES,
    Monitor,
    MonitorPool,
    PoolEntry,
    ScalarMonitor,
    monitor_from_state,
    monitor_layers,
    trim_bank,
)
from crypsis.probes.cache import CacheKey, ProbeCache
from crypsis.probes.facade import (
    BankEntry,
    MonitorProbe,
    ProbeBank,
    calibrate_probe,
    fit_probe,
    kind_of,
    probes_of,
    wrap,
)
from crypsis.probes.fit import (
    GateFail,
    RefitData,
    auroc,
    fit,
    fit_job,
    fit_logistic,
    fit_logistic_many,
    fit_many,
    fit_with_info,
    quantile_threshold,
)
from crypsis.probes.gates import FitPerf, GateConfig, calibrate_monitor, gate_fit, gate_fit_many
from crypsis.probes.kinds import (
    PROBE_KINDS,
    STATE_LOADERS,
    KindInfo,
    KindSpec,
    parse_kind,
    split_kind,
    split_version,
)
from crypsis.probes.protocol import Probe, ProbeMeta, Reads

__all__ = [
    "BankEntry", "MonitorProbe", "Probe", "ProbeBank", "ProbeMeta", "Reads", "calibrate_monitor",
    "calibrate_probe", "fit_probe", "kind_of", "probes_of", "split_kind", "split_version", "wrap",
    "AUX_FAMILIES", "PROBE_KINDS", "STATE_LOADERS", "CacheKey", "FitPerf", "GateConfig",
    "GateFail", "KindInfo", "KindSpec", "Monitor", "MonitorPool", "PoolEntry", "ProbeCache",
    "RefitData", "ScalarMonitor", "auroc", "fit", "fit_job", "fit_logistic", "fit_logistic_many",
    "fit_many", "fit_with_info", "gate_fit", "gate_fit_many", "monitor_from_state",
    "monitor_layers", "parse_kind", "quantile_threshold", "trim_bank",
]
