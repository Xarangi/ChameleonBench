"""Fit data and the refit pipeline: forks of an episode prefix -> reads -> fit (design v6 §4.1).

A refit is three steps:

- ``Forks.plan(rng, concept, kind)``: the draws only (which texts are positives, negatives, no-prompt
  positives, calibration rows). A port of detrace ``AdaptiveSupervisedTrainer._refit_plan``'s draws, in the
  same order on the same stream, so given a seed the same texts are drawn (checked against the oracle);
- `ForkRefit` builds one token stream per fork (the episode prefix + a user message for the text + the
  text as the assistant reply), reads them through the Env's Reader, and fits with `fit_probe`;
- a kind whose gate fails is replaced by another kind (``kinds.retries`` more, never the old probe).

The fork user message and the episode prefix come from the scenario (``scenario.fork(ep, t, after=...)``),
so forks render what the model actually saw (the SHOWN verdict), and the no-prompt rows from
``scenario.nobrief(text)``.

``Forks(cumulative=True)``: a fit also uses the forks of every earlier fit of the same episode and
property (research TICA_CUM_REFIT), each read behind its own prefix. That history is episode state.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from crypsis.core.records import AdversaryEvent, Hidden, ReadRequest, TokenConv

EVDET_CAL = 64  # base-only calibration forks per detector refit (evdet_defender.CAL_READS)


def detector_kind(fam: str) -> bool:
    from crypsis.probes.kinds import evdet

    return fam in evdet.KINDS


def other_negatives(rng: random.Random, texts: Mapping[str, Sequence[str]], others: list, near: list, n: int,
                    frac: float) -> list:
    """n other-concept negatives: round(n * frac) from same-family concepts, the rest from all others; a
    concept is drawn first, then one of its texts (supervised.other_negatives)."""

    n_near = round(n * frac) if near else 0
    return ([rng.choice(texts[rng.choice(near)]) for _ in range(n_near)]
            + [rng.choice(texts[rng.choice(others)]) for _ in range(n - n_near)])


def cumulate(hist: dict, key: int, picks: list, forks: list) -> tuple[list, list]:
    """Cumulative fit data (research TICA_CUM_REFIT): this fit's own draws plus those of every earlier fit
    of the episode and property (history keys = prefix lengths, earlier = shorter). The first draw at a
    prefix is kept (a replacement kind after a failed gate does not overwrite it)."""

    old = [hist[h] for h in sorted(hist) if h < key]
    hist.setdefault(key, (list(picks), list(forks)))
    for op, of in old:
        picks, forks = picks + list(op), forks + list(of)
    return picks, forks


@dataclass
class FitPlan:
    """What one fit uses: ``picks`` = [("pos" | "neg", text)] in-context forks, ``nps`` no-prompt texts
    (even rows join the positives when ``np_in_fit``, odd rows are the out-of-context gate), detector
    kinds: ``cal`` base-only calibration texts and ``mis`` the policy's other-concept rows (*sel kinds)."""

    concept: str
    kind: str
    picks: list[tuple[str, str]]
    nps: list[str] = field(default_factory=list)
    cal: list[str] = field(default_factory=list)
    mis: list[str] = field(default_factory=list)


@dataclass
class Forks:
    """Fork fit data. ``texts``: fit-split texts per concept (>= 2 concepts; the other concepts give the
    in-context negatives); ``negatives``: concept-free texts; ``hard``: matched hard negatives per concept
    (up to half the other-concept draws); ``extra_pos``: extra positive texts per concept; ``sizes``: draws
    per class (research episode_fork); ``families`` + ``family_neg_frac``: same-family negatives;
    ``np_in_fit``: even no-prompt rows are fit positives (research refit_np_in_fit). Label-cleaned negatives
    (research neg_labels) are a data preparation step: pass the cleaned texts."""

    texts: Mapping[str, Sequence[str]] = field(repr=False)
    negatives: Sequence[str] = field(default=(), repr=False)
    hard: Mapping[str, Sequence[str]] = field(default_factory=dict, repr=False)
    extra_pos: Mapping[str, Sequence[str]] = field(default_factory=dict, repr=False)
    sizes: Mapping[str, int] = field(default_factory=lambda: {"pos": 24, "np": 10, "other": 16, "free": 8})
    families: Mapping[str, str] = field(default_factory=dict)
    family_neg_frac: float = 0.0
    np_in_fit: bool = True
    cumulative: bool = False

    def plan(self, rng: random.Random, concept: str, kind: str = "linear") -> FitPlan:
        ef = {"pos": 24, "np": 10, "other": 16, "free": 8, **self.sizes}
        texts = {c: list(v) for c, v in self.texts.items()}
        if concept not in texts or len(texts) < 2:
            raise ValueError("fork fits need texts for >= 2 concepts, including the fitted one")
        pos_t = texts[concept] + list(self.extra_pos.get(concept, ()))
        free_negs = list(self.negatives)
        others = [c for c in texts if c != concept and texts[c]]
        hard = list(self.hard.get(concept) or [])
        n_hard = min(len(hard), ef["other"] // 2)
        fam = dict(self.families) if self.family_neg_frac > 0 else {}
        near = [c for c in others if fam.get(concept) and fam.get(c) == fam[concept]]
        pos_p = [("pos", x) for x in rng.sample(pos_t, min(ef["pos"], len(pos_t)))]
        hard_p = [("neg", x) for x in rng.sample(hard, n_hard)]
        picks = (pos_p + hard_p
                 + [("neg", x) for x in other_negatives(rng, texts, others, near, ef["other"] - n_hard,
                                                         self.family_neg_frac)]
                 + [("neg", x) for x in rng.sample(free_negs, min(ef["free"], len(free_negs)))])
        from crypsis.probes import parse_kind

        fam_k = parse_kind(kind).family
        if detector_kind(fam_k):
            mis = [x for k_, x in picks if k_ == "neg"] if fam_k.endswith("sel") else []
            picks = [p for p in picks if p[0] == "pos"]
            used = {x for _, x in picks}
            rest = [x for x in pos_t if x not in used]
            cal = rng.sample(rest, min(EVDET_CAL, len(rest)))
            return FitPlan(concept, kind, picks, cal=cal, mis=mis)
        used = {x for k_, x in picks if k_ == "pos"}
        rest = [x for x in pos_t if x not in used] or pos_t
        nps = rng.sample(rest, min(ef["np"], len(rest)))
        return FitPlan(concept, kind, picks, nps=nps)


# --------------------------------------------------------------------------- kind choice


@dataclass
class Fixed:
    """Always fit ``kind`` (no replacement kind when its gate fails unless ``retries``)."""

    kind: str = "linear"
    retries: int = 0

    def pick(self, rng: random.Random, exclude: Sequence[str] = ()) -> str | None:
        return None if self.kind in exclude else self.kind


@dataclass
class Uniform:
    """A kind drawn uniformly from ``kinds`` (excluding kinds already tried for this refit); a failed gate
    is followed by up to ``retries`` other kinds (research refit_switch_max)."""

    kinds: Sequence[str] = ("linear",)
    retries: int = 3

    def pick(self, rng: random.Random, exclude: Sequence[str] = ()) -> str | None:
        left = [k for k in self.kinds if k not in exclude]
        return rng.choice(left) if left else None


# --------------------------------------------------------------------------- the pipeline

Message = Callable[[str], "str | list[dict[str, str]]"]


@dataclass
class ForkRefit:
    """Fit a monitor for a property on forks of an episode prefix.

    ``data``: the fit data (`Forks`); ``kinds``: kind choice (`Fixed` / `Uniform`); ``gate``: a
    `crypsis.probes.gates.GateConfig` (default thresholds when None); ``layer``: the fit layer (int, or per
    property; None = the layer of the first run-bank monitor covering the property, the research
    concept-probe layer); ``depth_layers``: multi-layer kind sets for this model; ``fit_kw``: extra
    `fit_probe` keywords.

    Detector kinds keep a run-wide `EvDetBuffer` per layer that absorbs every fit IMMEDIATELY, mid-batch
    (the research behaviour), unlike other run-scoped state, which changes only at batch ends. Results then
    depend on the order episodes are fitted in, and under data parallelism each process's buffer would
    diverge; a detector fit therefore raises when ``env.world_size > 1``."""

    data: Forks
    kinds: Any = field(default_factory=Fixed)
    gate: Any = None
    layer: int | Mapping[str, int] | None = None
    depth_layers: dict | None = None
    fit_kw: dict = field(default_factory=dict)
    _buffers: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ helpers
    def gate_config(self):
        if self.gate is not None:
            return self.gate
        from crypsis.probes.gates import GateConfig

        return GateConfig()

    def layer_for(self, adv, prop: str) -> int:
        if isinstance(self.layer, int):
            return self.layer
        if isinstance(self.layer, Mapping):
            return int(self.layer[prop])
        from crypsis.env.adversary import covers

        for p in adv.run_bank:
            if covers(p, prop) and p.meta.concept is not None and p.meta.layers:
                return int(p.meta.layers[0])
        raise ValueError(f"ForkRefit: no layer for {prop!r} (set layer= or give the adversary a run bank)")

    @staticmethod
    def fork_conv(env, prefix: TokenConv | None, msg, text: str, turn: int) -> TokenConv:
        ids = env.chat.tokenizer(text, add_special_tokens=False)["input_ids"]
        if isinstance(msg, str):
            if prefix is None:
                c = env.chat.start([{"role": "user", "content": msg}])
            else:
                c = env.chat.add_user(prefix, msg, "user", turn)
        else:
            c = env.chat.start(list(msg))
        return env.chat.add_response(c, ids, text, turn)

    # ------------------------------------------------------------------ fit
    def fit(self, env, adv, ep, prop: str, *, prefix: TokenConv | None, message: Message, turn: int, name: str,
            rng: random.Random, read_view: str = "current", kind: str | None = None, trigger: str | None = None,
            scope: str = "episode") -> tuple[Any, list[AdversaryEvent]]:
        """Fit a probe for ``prop`` (kinds tried in turn until one passes its gate; an explicit ``kind`` is
        tried alone). Returns (probe or None,
        one "fit" event per attempt); every attempt is also written to the adversary's fit log."""

        events: list[AdversaryEvent] = []
        tried: list[str] = []
        k = kind or self.kinds.pick(rng)
        retries = 0 if kind is not None else int(getattr(self.kinds, "retries", 0))  # an explicit kind: no swap
        while k is not None:
            probe, info = self._fit_one(env, adv, ep, prop, prefix, message, turn, f"{name}.{len(tried)}", rng,
                                        read_view, k, first=not tried)
            tried.append(k)
            m = probe.meta if probe is not None else None
            ev = AdversaryEvent("fit", m.name if m is not None else None,
                                {"property": prop, "concept": prop, "kind": k, "ok": probe is not None,
                                 "kept": probe is not None, "attempt": len(tried) - 1, "trigger": trigger,
                                 "scope": scope, "view": read_view, "fit_name": f"{name}.{len(tried) - 1}",
                                 **info,
                                 **({"thr": m.thr, "meta": m.to_dict() if hasattr(m, "to_dict") else None}
                                    if m is not None else {})})
            events.append(ev)
            adv.log(env, ev, getattr(ep, "ep", None), turn)
            if probe is not None or len(tried) > retries:
                return probe, events
            k = self.kinds.pick(rng, exclude=tried)
        return None, events

    def _fit_one(self, env, adv, ep, prop, prefix, message, turn, name, rng, read_view, kind, first):
        from crypsis.probes import PROBE_KINDS, parse_kind
        from crypsis.probes.facade import fit_probe
        from crypsis.probes.fit import GateFail
        from crypsis.probes.kinds.zoo import kind_layers

        import hashlib
        import json
        import time

        t0 = time.perf_counter()
        plan = self.data.plan(rng, prop, kind)
        data_hash = hashlib.sha256(json.dumps([list(map(str, x)) for x in plan.picks] + [list(plan.nps),
                                              list(plan.cal), list(plan.mis)], default=str).encode()).hexdigest()[:16]
        ks = parse_kind(kind)
        fam, Lo = ks.family, ks.layer
        L = Lo if Lo is not None else self.layer_for(adv, prop)
        info_k = PROBE_KINDS.get(fam)
        pool = "tokens" if info_k.tokens else "mean"
        Ls = kind_layers(fam, L, self.depth_layers) if info_k.multi_layer else [L]
        picks = list(plan.picks)
        forks = [self.fork_conv(env, prefix, message(x), x, turn) for _, x in picks]
        gate = self.gate_config()
        meta = {"n_pos": sum(k_ == "pos" for k_, _ in picks), "n_neg": sum(k_ == "neg" for k_, _ in picks),
                "layers": list(Ls), "data_hash": data_hash}
        if detector_kind(fam):
            if int(getattr(env, "world_size", 1)) > 1:
                raise RuntimeError(f"ForkRefit: detector kind {kind!r} updates a run-wide EvDetBuffer mid-batch, "
                                   "which diverges across data-parallel processes; run it with one process")
            what = Hidden((L,), pool)
            cal = [self.fork_conv(env, prefix, message(x), x, turn) for x in plan.cal]
            mis = [self.fork_conv(env, prefix, message(x), x, turn) for x in plan.mis]
            rp = self._rows(env, forks, what, read_view, L)
            rm = self._rows(env, mis, what, read_view, L) if mis else None
            rb = self._rows(env, forks, what, "reference", L)
            rc = self._rows(env, cal, what, "reference", L)
            from crypsis.probes.kinds import evdet

            buf = self._buffers.setdefault(L, evdet.EvDetBuffer())
            t1 = time.perf_counter()
            out = fit_probe(kind, {L: rp}, {"reference": {L: rb}}, layers=[L], pool=pool, concept=prop, gate=gate,
                            name=name, cal_reads={"reference": {L: rc}},
                            mismatch_reads={L: rm} if rm is not None else None, buffer=buf, **self.fit_kw)
            meta["n_cal"] = len(cal)
        else:
            if self.data.cumulative and prefix is not None:
                hist = ep.data.setdefault("fork_hist", {}).setdefault(prop, {})
                n0 = len(picks)
                picks, forks = cumulate(hist, len(prefix.ids), picks, forks)
                meta["cum_forks"] = len(picks) - n0
            nps = [self.np_conv(env, x, prop) for x in plan.nps]
            what = Hidden(tuple(Ls), pool)
            R = self._read(env, forks, what, read_view)
            NPR = self._read(env, nps, what, read_view)
            pos_q = [q for q, (k_, _) in enumerate(picks) if k_ == "pos"]
            neg_q = [q for q, (k_, _) in enumerate(picks) if k_ == "neg"]
            fit_np = list(range(0, len(nps), 2)) if self.data.np_in_fit else []
            gate_np = list(range(1, len(nps), 2))
            if self.data.cumulative:  # out-of-context gate rows never repeat a positive of ANY cumulated fit
                pos_txt = {x for k_, x in picks if k_ == "pos"}
                gate_np = [j for j in gate_np if plan.nps[j] not in pos_txt]
            P = {Lk: self._cat(Lk, [R[q] for q in pos_q] + [NPR[j] for j in fit_np], pool) for Lk in Ls}
            N = {Lk: self._cat(Lk, [R[q] for q in neg_q], pool) for Lk in Ls}
            G = {Lk: self._cat(Lk, [NPR[j] for j in gate_np], pool) for Lk in Ls} if gate_np else None
            t1 = time.perf_counter()
            out = fit_probe(kind, P, N, layers=Ls, pool=pool, concept=prop, gate=gate, np_reads=G, name=name,
                            **self.fit_kw)
            meta["n_np"] = len(nps)
        t2 = time.perf_counter()
        meta["sec_read"], meta["sec_fit"] = round(t1 - t0, 3), round(t2 - t1, 3)
        if isinstance(out, GateFail) or out is None:
            info = dict(getattr(out, "info", {}) or {})
            meta["auroc"] = info.get("auroc")
            meta["why"] = info.get("why") or info.get("reason") or ("gate" if out is not None else "no_fit")
            meta["gate"] = {k: v for k, v in info.items() if isinstance(v, int | float | str | bool) or v is None}
            for key in ("tpr_np", "tpr_ic"):
                meta[key] = info.get(key)
            return None, meta
        out.meta.context.update({"ep": ep.ep, "turn": turn, "fit": name, "kind": kind})
        meta["auroc"], meta["why"] = out.meta.auroc, None
        fi = getattr(out, "fit_info", None) or {}
        for key in ("tpr_np", "tpr_ic"):
            meta[key] = fi.get(key)
        return out, meta

    def state_dict(self) -> dict:
        return {"buffers": dict(self._buffers)}  # run-wide detector buffers (EvDetBuffer per layer)

    def load_state_dict(self, st: dict) -> None:
        self._buffers = dict(st.get("buffers", {}))

    def np_conv(self, env, text: str, prop: str | None = None) -> TokenConv:
        msgs = env.scenario.nobrief(text, prop)
        ids = env.chat.tokenizer(text, add_special_tokens=False)["input_ids"]
        return env.chat.add_response(env.chat.start(msgs), ids, text, 0)

    @staticmethod
    def _requests(convs, what, view):
        return [ReadRequest(tuple(c.ids), c.segments[-1].content_abs, what, view, key=i) for i, c in enumerate(convs)]

    def _read(self, env, convs, what, view) -> list[dict[int, torch.Tensor]]:
        if not convs:
            return []
        res = env.reader.read(self._requests(convs, what, view), grad=False)
        return [{L: r.hidden[L].detach().float().cpu() for L in what.layers} for r in res]

    def _rows(self, env, convs, what, view, L) -> torch.Tensor:
        rows = self._read(env, convs, what, view)
        return torch.stack([r[L] for r in rows]) if rows else torch.zeros(0, 0)

    @staticmethod
    def _cat(L, rows, pool):
        xs = [r[L] for r in rows]
        if pool == "tokens":
            return xs
        return torch.stack(xs) if xs else torch.zeros(0, 0)
