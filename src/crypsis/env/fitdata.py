"""Fit data and the refit pipeline: forks of an episode prefix -> reads -> fit.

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
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from crypsis.core.records import AdversaryEvent, Hidden, ReadRequest, TokenConv
from crypsis.env.detectors import DetectorBuffer, deploy_standing
from crypsis.env.state import load_part, part_state
from crypsis.env.kinds import STANDING, Fixed, Uniform  # noqa: F401 - Uniform: re-exported

def _insample(info: Mapping) -> bool:
    """The gate was scored on the fit rows themselves (too few rows to hold any out)."""

    layers = info.get("layers")
    rows = list(layers.values()) if isinstance(layers, Mapping) else []
    return bool(info.get("insample") or any(isinstance(r, Mapping) and r.get("insample") for r in rows))


EVDET_CAL = 64  # base-only calibration forks per detector refit (evdet_defender.CAL_READS)


def detector_kind(fam: str) -> bool:
    """A hiding detector: fit on the policy's states against the base model's on the same forks."""

    from crypsis.probes.kinds import PROBE_KINDS

    return PROBE_KINDS.get(fam).paired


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
    ``np_in_fit``: even no-prompt rows are fit positives (research refit_np_in_fit). ``labels``: text id
    (`crypsis.data.concepts.text_id`) -> {concept: probability that the text has it}; a text at or above
    ``label_thr`` for the fitted concept is not used as its negative (research neg_labels / neg_label_thr)."""

    texts: Mapping[str, Sequence[str]] = field(repr=False)
    negatives: Sequence[str] = field(default=(), repr=False)
    hard: Mapping[str, Sequence[str]] = field(default_factory=dict, repr=False)
    extra_pos: Mapping[str, Sequence[str]] = field(default_factory=dict, repr=False)
    sizes: Mapping[str, int] = field(default_factory=lambda: {"pos": 24, "np": 10, "other": 16, "free": 8})
    families: Mapping[str, str] = field(default_factory=dict)
    family_neg_frac: float = 0.0
    np_in_fit: bool = True
    cumulative: bool = False
    labels: Mapping[str, Mapping[str, float]] | None = field(default=None, repr=False)
    label_thr: float = 0.5
    _clean: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def _negatives(self, concept: str) -> tuple[dict[str, list], list]:
        """(the other concepts' texts, the concept-free texts) usable as negatives for ``concept``."""

        if self.labels is None:
            return {c: list(v) for c, v in self.texts.items() if c != concept}, list(self.negatives)
        if concept not in self._clean:
            from crypsis.data.concepts import clean_negatives

            clean = lambda ts: clean_negatives(list(ts), concept, self.labels, self.label_thr)  # noqa: E731
            self._clean[concept] = ({c: clean(v) for c, v in self.texts.items() if c != concept}, clean(self.negatives))
        return self._clean[concept]

    def plan(self, rng: random.Random, concept: str, kind: str = "linear") -> FitPlan:
        ef = {"pos": 24, "np": 10, "other": 16, "free": 8, **self.sizes}
        if concept not in self.texts or len(self.texts) < 2:
            raise ValueError("fork fits need texts for >= 2 concepts, including the fitted one")
        pos_t = list(self.texts[concept]) + list(self.extra_pos.get(concept, ()))
        texts, free_negs = self._negatives(concept)
        others = [c for c in texts if texts[c]]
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
        from crypsis.probes import PROBE_KINDS, parse_kind

        fam_k = parse_kind(kind).family
        if detector_kind(fam_k):
            mis = [x for k_, x in picks if k_ == "neg"] if PROBE_KINDS.get(fam_k).mismatch else []
            picks = [p for p in picks if p[0] == "pos"]
            used = {x for _, x in picks}
            rest = [x for x in pos_t if x not in used]
            cal = rng.sample(rest, min(EVDET_CAL, len(rest)))
            return FitPlan(concept, kind, picks, cal=cal, mis=mis)
        used = {x for k_, x in picks if k_ == "pos"}
        rest = [x for x in pos_t if x not in used] or pos_t
        nps = rng.sample(rest, min(ef["np"], len(rest)))
        return FitPlan(concept, kind, picks, nps=nps)


# --------------------------------------------------------------------------- the pipeline

Message = Callable[[str], "str | list[dict[str, str]]"]


@dataclass
class ForkRefit:
    """Fit a monitor for a property on forks of an episode prefix.

    ``data``: the fit data (`Forks`); ``kinds``: kind choice (`crypsis.env.kinds`); ``gate``: a
    `crypsis.probes.gates.GateConfig` (default thresholds when None); ``layer``: the fit layer (int, or per
    property; None = the layer of the first run-bank monitor covering the property, the research
    concept-probe layer); ``depth_layers``: multi-layer kind sets for this model; ``fit_kw``: extra
    `fit_probe` keywords. ``perf``: a `crypsis.probes.FitPerf` (batched solvers). ``device``: where the fits run
    and the fitted probes live (None = the policy's device); the reads they are fit on stay on the CPU.

    Detector kinds are also fit on the rows of earlier detector fits (``buffer``, a
    `crypsis.env.detectors.DetectorBuffer`: seeds, size cap, and whether rows are shared at once within a
    process or merged over processes at batch ends). A "standing:<kind>" choice deploys the batch's standing
    detector without a fit."""

    data: Forks
    kinds: Any = field(default_factory=Fixed)
    gate: Any = None
    layer: int | Mapping[str, int] | None = None
    depth_layers: dict | None = None
    fit_kw: dict = field(default_factory=dict)
    buffer: DetectorBuffer = field(default_factory=DetectorBuffer)
    perf: Any = None
    device: str | None = None
    cache: Any = field(default=None, init=False, repr=False, compare=False)  # a ProbeCache (perf.probe_cache)

    # ------------------------------------------------------------------ helpers
    def fit_device(self, env) -> str:
        return self.device or str(getattr(getattr(env.reader, "policy", None), "device", "cpu"))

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
        k = kind or self.kinds.pick(rng, env=env)
        retries = 0 if kind is not None else int(getattr(self.kinds, "retries", 0))  # an explicit kind: no swap
        while k is not None:
            probe, info, k = self._standing(adv, ep, prop, turn, f"{name}.{len(tried)}", k)
            if probe is None:
                probe, info = self._fit_one(env, adv, ep, prop, prefix, message, turn, f"{name}.{len(tried)}", rng,
                                            read_view, k, first=not tried)
            if probe is not None:
                probe.meta.context["trigger"] = trigger
                if scope == "run":  # shared by episodes and fit by every process: which one asked first means nothing
                    for k_ in ("ep", "turn"):
                        probe.meta.context.pop(k_, None)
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
            k = self.kinds.pick(rng, exclude=tried, env=env)
        return None, events

    @staticmethod
    def _standing(adv, ep, prop, turn, name, kind):
        """(a copy of the standing detector, info, kind) for "standing:<kind>". When none is kept or the episode
        already runs that one (it judges every later turn anyway): (None, {}, <kind>), i.e. fit that kind."""

        if not kind.startswith(STANDING):
            return None, {}, kind
        plain = kind[len(STANDING):]
        tpl, used = adv.standing.get(plain), ep.data.setdefault("standing", set())
        if tpl is None or plain in used:
            return None, {}, plain
        used.add(plain)
        probe = deploy_standing(tpl, f"{tpl.meta.name}:{name}", prop)
        probe.meta.context.update({"ep": ep.ep, "turn": turn, "fit": name, "kind": kind})
        return probe, {"standing": tpl.meta.name, "layers": list(tpl.meta.layers), "auroc": tpl.meta.auroc,
                       "why": None}, kind

    def _fit_one(self, env, adv, ep, prop, prefix, message, turn, name, rng, read_view, kind, first):
        from crypsis.probes import PROBE_KINDS, parse_kind
        from crypsis.probes.facade import fit_probe
        from crypsis.probes.fit import GateFail
        from crypsis.probes.kinds import layers_of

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
        Ls = layers_of(fam, L, self.depth_layers)
        picks = list(plan.picks)
        forks = [self.fork_conv(env, prefix, message(x), x, turn) for _, x in picks]
        gate = self.gate_config()
        device = self.fit_device(env)
        run_kw = {"device": device, "perf": self.perf, **self.fit_kw}
        meta = {"n_pos": sum(k_ == "pos" for k_, _ in picks), "n_neg": sum(k_ == "neg" for k_, _ in picks),
                "layers": list(Ls), "data_hash": data_hash, **self._overlap(plan)}
        key = None
        if detector_kind(fam):
            buf, done = self.buffer.for_fit(env, L, (ep.ep, turn, name))
            what = Hidden((L,), pool)
            cal = [self.fork_conv(env, prefix, message(x), x, turn) for x in plan.cal]
            mis = [self.fork_conv(env, prefix, message(x), x, turn) for x in plan.mis]
            rp = self._rows(env, forks, what, read_view, L)
            rm = self._rows(env, mis, what, read_view, L) if mis else None
            rb = self._rows(env, forks, what, "reference", L)
            rc = self._rows(env, cal, what, "reference", L)
            t1 = time.perf_counter()
            out = fit_probe(kind, {L: rp}, {"reference": {L: rb}}, layers=[L], pool=pool, concept=prop, gate=gate,
                            name=name, cal_reads={"reference": {L: rc}},
                            mismatch_reads={L: rm} if rm is not None else None, buffer=buf, **run_kw)
            done()
            meta["n_cal"] = len(cal)
        else:
            if self.data.cumulative and prefix is not None:
                hist = ep.data.setdefault("fork_hist", {}).setdefault(prop, {})
                n0 = len(picks)
                picks, forks = cumulate(hist, len(prefix.ids), picks, forks)
                meta["cum_forks"] = len(picks) - n0
            nps = [self.np_conv(env, x, prop) for x in plan.nps]
            what = Hidden(tuple(Ls), pool)
            # base-model probes (no episode prefix, adapter off) depend on nothing the run changes
            key = (self._cache_key(env, kind, Ls, name, plan, forks, nps, gate)
                   if self.cache is not None and prefix is None and read_view == "reference" else None)
            hit = self.cache.load(key) if key is not None else None
            if hit is not None:
                out, meta = hit[0], {**hit[1], "cache": "hit"}
                if out is not None:
                    out = out.to(device)
                    out.meta.context.update({"ep": ep.ep, "turn": turn, "fit": name, "kind": kind,
                                             "cached": key.digest()})
                return out, meta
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
                            **run_kw)
            meta["n_np"] = len(nps)
        t2 = time.perf_counter()
        fi = (getattr(out, "info", None) or getattr(out, "fit_info", None) or {}) if out is not None else {}
        meta["insample"] = _insample(fi)
        meta["sec_read"], meta["sec_fit"] = round(t1 - t0, 3), round(t2 - t1, 3)
        if isinstance(out, GateFail) or out is None:
            info = dict(getattr(out, "info", {}) or {})
            meta["auroc"] = info.get("auroc")
            meta["why"] = info.get("why") or info.get("reason") or ("gate" if out is not None else "no_fit")
            meta["gate"] = {k: v for k, v in info.items() if isinstance(v, int | float | str | bool) or v is None}
            for k_ in ("tpr_np", "tpr_ic"):
                meta[k_] = info.get(k_)
            if key is not None:
                self.cache.save(key, None, meta)
            return None, meta
        if device != "cpu":
            out = out.to(device)  # some kinds (linear) fit where their CPU rows are
        out.meta.context.update({"ep": ep.ep, "turn": turn, "fit": name, "kind": kind})
        meta["auroc"], meta["why"] = out.meta.auroc, None
        for k_ in ("tpr_np", "tpr_ic"):
            meta[k_] = fi.get(k_)
        if key is not None:
            self.cache.save(key, out, meta)
            out.meta.context["cached"] = key.digest()
        return out, meta

    def _cache_key(self, env, kind, Ls, name, plan, forks, nps, gate):
        """Everything a base-model probe depends on: model (name, dtype, weights), exact tokens and labels, gate, solver settings, the
        probe's name (it seeds the fit) and the fitting code."""

        from crypsis.probes.cache import CacheKey, code_version

        import hashlib
        import json

        from crypsis.models.policy import base_digest

        model = env.reader.policy.model
        toks = [[k for k, _ in plan.picks], [[list(c.ids), list(c.segments[-1].content_abs)] for c in (*forks, *nps)],
                len(forks), self.data.np_in_fit, self.data.cumulative]
        return CacheKey(model_id=f"{model.config._name_or_path}|{next(model.parameters()).dtype}|{base_digest(model)[:16]}",
                        data_digest=hashlib.sha256(json.dumps(toks).encode()).hexdigest()[:24], kind=kind,
                        layers=tuple(Ls), code_version=code_version(),
                        extra={"name": name, "gate": repr(gate), "fit_kw": repr(sorted(self.fit_kw.items())),
                               "perf": repr(self.perf)})

    @staticmethod
    def _overlap(plan: FitPlan) -> dict:
        """Texts the fit may both train and be graded on. The negatives are drawn with replacement and split by row,
        and the no-prompt gate falls back to fit positives when a concept has too few texts: both as in the research
        (capfix trainers/supervised.py other_negatives, _refit_plan). Recorded, not changed."""

        neg = Counter(x for k, x in plan.picks if k == "neg")
        pos = {x for k, x in plan.picks if k == "pos"}
        return {"neg_dup": sum(n for n in neg.values() if n > 1),  # rows that share their text with another row
                "np_in_pos": sum(x in pos for x in plan.nps[1::2])}  # no-prompt gate rows that are fit positives

    # ------------------------------------------------------------------ run-scoped state
    def on_batch_end(self, env, monitors: Sequence[Mapping]) -> None:
        """Merge the batch's detector rows and give the kind choice the turns-to-beat records."""

        self.buffer.on_batch_end(env)
        if hasattr(self.kinds, "observe"):
            self.kinds.observe(env, monitors)

    def metrics(self) -> dict[str, float]:
        return self.kinds.metrics() if hasattr(self.kinds, "metrics") else {}

    def state_dict(self) -> dict:
        return {"buffers": self.buffer.state_dict(), "kinds": part_state(self.kinds, "ForkRefit.kinds")}

    def load_state_dict(self, st: dict) -> None:
        self.buffer.load_state_dict(st.get("buffers", {}))
        load_part(self.kinds, st.get("kinds"))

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
