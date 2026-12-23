"""The ``fit`` stage: base probe banks on the base model.

For each concept, positives are that concept's texts and negatives are the other concepts' texts plus the
negative texts. Each text is rendered as a no-brief conversation (the scenario format's opening for the text,
then the text as the assistant reply) and read over the assistant content with the adapter off (view
"reference"). One probe is fit per (concept, kind) with ``fit_probe`` and gated with ``gate``; every attempt is
a row for probes.jsonl. Draws use streams derived from ``seed``; nothing reads global random state.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from crypsis.core.records import Hidden, ReadRequest
from crypsis.core.rng import derive
from crypsis.probes.spans import SPANS, WHOLE, read_span


@dataclass
class BankFit:
    """What a fit run fits. ``pools``: concept -> texts; ``negatives``: texts of no concept; ``kinds``: probe
    kinds; ``layers``: absolute layers (with a gate, "linear" keeps the best layer that clears it; other
    single-layer kinds use the first, or their own "kind@layer");
    ``n_pos`` / ``n_neg``: texts per side (fewer if the pools are smaller); ``gate``: a GateConfig (None =
    uncalibrated, thr 0); ``format``: the scenario `Format` whose no-brief opening frames each text (None =
    the text itself as the user turn); ``view``: what the fit reads, "reference" (adapter
    off) or "current"; deployed, the probes always read the current model;
    ``concepts``: fit probes for these only (None = every concept of ``pools``; the others still give negatives);
    ``brief``: a system message put before every text, positives and negatives alike, with ``{concept}`` = the probe's
    concept (`SingleTurn.brief_template`): fit a trained model as it is raced, since it may hide only when briefed;
    ``span``: the tokens of each text the probe reads, a rule of `crypsis.probes.spans` ("final_answer": only the line
    that states the result); ``perf``: a `crypsis.probes.FitPerf`; ``device``: where the fits run
    (None = the policy's; the bank is kept on the CPU)."""

    pools: Mapping[str, Sequence[str]]
    kinds: tuple[str, ...] = ("linear",)
    layers: tuple[int, ...] = (12,)
    negatives: Sequence[str] = ()
    n_pos: int = 128
    n_neg: int = 256
    gate: Any = None
    format: Any = None
    view: str = "reference"
    concepts: Sequence[str] | None = None
    brief: str | None = None
    span: str = WHOLE
    name_template: str = "base_{concept}_{kind}"
    fit_kw: dict = field(default_factory=dict)
    perf: Any = None
    device: str | None = None

    def __post_init__(self) -> None:
        from crypsis.probes.kinds import PROBE_KINDS, split_kind

        for k in self.kinds:
            PROBE_KINDS.get(split_kind(k)[0])  # an unknown kind fails here, before any model is loaded
        SPANS.get(self.span)
        if self.brief is not None and "{concept}" not in self.brief:
            raise ValueError("BankFit.brief: the message must name the concept with {concept}")


def _messages(fmt, text: str, concept: str | None, system: str | None = None) -> list[dict[str, str]]:
    head = [{"role": "system", "content": system}] if system else []
    if fmt is None:
        return [*head, {"role": "user", "content": text}]
    return head + list(fmt.opening(text, concept, brief=False))


def _convs(chat, fmt, texts: Sequence[str], concept: str | None, system: str | None = None):
    out = []
    for x in texts:
        ids = chat.tokenizer(x, add_special_tokens=False)["input_ids"]
        out.append(chat.add_response(chat.start(_messages(fmt, x, concept, system)), ids, x, 0))
    return out


def _read(reader, convs, layers: Sequence[int], pool: str, view: str, spans):
    if not convs:
        return {L: ([] if pool == "tokens" else None) for L in layers}
    what = Hidden(tuple(layers), pool)
    reqs = [ReadRequest(tuple(c.ids), s, what, view, key=i) for i, (c, s) in enumerate(zip(convs, spans, strict=True))]
    res = reader.read(reqs, grad=False)
    import torch

    out = {}
    for L in layers:
        xs = [r.hidden[L].detach().float().cpu() for r in res]
        out[L] = xs if pool == "tokens" else torch.stack(xs)
    return out


def fit_bank(policy, chat, reader, spec: BankFit, *, seed: int = 0):
    """Fit the bank. Returns (ProbeBank, rows): one row per (concept, kind) attempt, kept or not."""

    from crypsis.probes.facade import ProbeBank, fit_probe
    from crypsis.probes.fit import GateFail
    from crypsis.probes.kinds import PROBE_KINDS, split_kind

    bank, rows = ProbeBank(), []
    run_kw = {"device": spec.device or str(getattr(policy, "device", "cpu")), "perf": spec.perf, **spec.fit_kw}
    concepts = sorted(spec.pools)
    if missing := sorted(set(spec.concepts or ()) - set(concepts)):
        raise ValueError(f"BankFit.concepts: {missing} are not in the pools")
    for c in concepts if spec.concepts is None else sorted(set(spec.concepts)):
        rng = random.Random(derive(seed, "bankfit", c))
        pos = list(spec.pools[c])
        rng.shuffle(pos)
        pos = pos[: spec.n_pos]
        others = [x for o in concepts if o != c for x in spec.pools[o]] + list(spec.negatives)
        rng.shuffle(others)
        neg = others[: spec.n_neg]
        data_hash = hashlib.sha256(json.dumps([pos, neg]).encode()).hexdigest()[:16]
        system = spec.brief.format(concept=c) if spec.brief else None
        pc, nc = _convs(chat, spec.format, pos, c, system), _convs(chat, spec.format, neg, None, system)
        ps, ns = ([read_span(spec.span, chat.tokenizer, x.ids, x.segments[-1].content_abs) for x in cs]
                  for cs in (pc, nc))
        for kind in spec.kinds:
            fam, _ = split_kind(kind)
            info = PROBE_KINDS.get(fam)
            pool = "tokens" if info.tokens else "mean"
            t0 = time.perf_counter()
            P = _read(reader, pc, spec.layers, pool, spec.view, ps)
            N = _read(reader, nc, spec.layers, pool, spec.view, ns)
            t1 = time.perf_counter()
            name = spec.name_template.format(concept=c, kind=kind)
            out = fit_probe(kind, P, N, layers=list(spec.layers), pool=pool, concept=c, gate=spec.gate, name=name,
                            span=spec.span, seed=derive(seed, "fit", name) & 0x7FFFFFFF, **run_kw)
            t2 = time.perf_counter()
            row = {"event": "fit", "concept": c, "kind": kind, "trigger": "bank", "scope": "run", "attempt": 0,
                   "n_pos": len(pos), "n_neg": len(neg), "data_hash": data_hash, "layers": list(spec.layers),
                   "sec_read": round(t1 - t0, 3), "sec_fit": round(t2 - t1, 3)}
            if isinstance(out, GateFail) or out is None:
                gi = dict(getattr(out, "info", {}) or {})
                row.update(kept=False, monitor=None, why=gi.get("why") or gi.get("reason") or "gate",
                           auroc=gi.get("auroc"),
                           gate={k: v for k, v in gi.items() if isinstance(v, int | float | str | bool) or v is None})
            else:
                out = out.to("cpu")
                bank.add(out)
                row.update(kept=True, monitor=out.meta.name, why=None, auroc=out.meta.auroc, thr=out.meta.thr,
                           meta=out.meta.to_dict())
            rows.append(row)
    return bank, rows
