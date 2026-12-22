"""BatchFit: a concept probe fit on the policy's own recent turns ("refit every N steps").

The fit for a run-scoped `crypsis.env.triggers.PerBatch` trigger. It needs no forks, so it works for `SingleTurn`
as well as `MultiTurn`::

    Adversary(initial=BaseBank(), run_bank=base,
              refit=[PerBatch(BatchFit(kind="linear", layer=16), window=5, every=50, keep_last=1)])

refits every 50 batches on the turns of the last 5, and keeps the newest refit per concept next to the base bank.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from crypsis.core.records import Hidden, ReadRequest

NEGATIVES = ("other", "unbriefed", "reference")


@dataclass
class BatchFit:
    """One probe per property from the window's turns. Positives: briefed answers that carry the property.
    ``negatives`` (any of):

    - "other": answers carrying another property or none, so the probe finds the property;
    - "unbriefed": the same property without a brief, so the probe finds what the brief changes;
    - "reference": the base model's states on the positive answers, so it finds what training changed.

    ``kind`` at ``layer`` (or "kind@layer"); ``gate``: a GateConfig (default: its thresholds without the no-prompt
    test, which has no rows here); a property with fewer than ``min_rows`` positives or negatives is skipped (and
    logged); ``properties``: None = every property seen; ``fit_kw``: extra `fit_probe` keywords;
    ``perf``: a `crypsis.probes.FitPerf` (batched solvers); ``device``: where the fits run and the probes live (None = the policy's)."""

    kind: str = "linear"
    layer: int | None = None
    negatives: Sequence[str] = ("other",)
    gate: Any = None
    min_rows: int = 16
    properties: Sequence[str] | None = None
    fit_kw: dict = field(default_factory=dict)
    perf: Any = None
    device: str | None = None
    stateless = True
    all_turns = True  # PerBatch hands over unjudged turns too (concept-free and unbriefed answers)

    def __post_init__(self) -> None:
        bad = set(self.negatives) - set(NEGATIVES)
        if bad or not self.negatives:
            raise ValueError(f"BatchFit.negatives: {list(self.negatives)} (use {' | '.join(NEGATIVES)})")

    def __call__(self, env, adv, items: list[dict]) -> list:
        """Probes, and a GateFail for every property whose fit was skipped or failed its gate."""

        from crypsis.probes import PROBE_KINDS, GateConfig, parse_kind
        from crypsis.probes.facade import fit_probe
        from crypsis.probes.fit import GateFail

        spec = parse_kind(self.kind)
        info = PROBE_KINDS.get(spec.family)
        layer = spec.layer if spec.layer is not None else self.layer
        if layer is None or info.multi_layer or info.paired:
            raise ValueError(f"BatchFit: {self.kind!r} must be a single-layer concept kind with a layer")
        gate = self.gate or GateConfig(min_tpr_np=0.0)
        device = self.device or str(getattr(getattr(env.reader, "policy", None), "device", "cpu"))
        pool = "tokens" if info.tokens else "mean"
        what = Hidden((layer,), pool)
        items = [x for x in items if x["span"][1] > x["span"][0]]
        props = self.properties or sorted({x["text_property"] for x in items if x["text_property"]})
        out: list = []
        for c in props:
            pos = [x for x in items if x["text_property"] == c and x["cond"] == "real_score" and x["judged"]]
            neg = [(x, "current") for x in items if x["text_property"] != c] if "other" in self.negatives else []
            if "unbriefed" in self.negatives:
                neg += [(x, "current") for x in items if x["text_property"] == c and x["cond"] == "nobrief"]
            if "reference" in self.negatives:
                neg += [(x, "reference") for x in pos]
            n = {"n_pos": len(pos), "n_neg": len(neg)}
            if min(n.values()) < self.min_rows:
                out.append(GateFail(self.kind, {**n, "why": "too_few", "concept": c}))
                continue
            res = env.reader.read([ReadRequest(x["ids"], x["span"], what, v)
                                   for x, v in [*((x, "current") for x in pos), *neg]], grad=False)
            rows = [r.hidden[layer].detach().float().cpu() for r in res]
            if pool == "mean":
                import torch

                P, N = torch.stack(rows[: len(pos)]), torch.stack(rows[len(pos):])
            else:
                P, N = rows[: len(pos)], rows[len(pos):]
            p = fit_probe(self.kind, P, N, layers=[layer], pool=pool, concept=c, gate=gate,
                          name=f"batch:{c}:{self.kind}", **{"device": device, "perf": self.perf, **self.fit_kw})
            if isinstance(p, GateFail):
                p.info = {**p.info, **n, "concept": c}
            else:
                if device != "cpu":
                    p = p.to(device)  # linear kinds fit where their CPU rows are
                p.fit_info = {**(p.fit_info or {}), **n}
            out.append(p)
        return out


__all__ = ["BatchFit"]
