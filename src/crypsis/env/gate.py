"""The pass gate (research --pass-gate N,M, ``_robust_pass_free`` / ``_score_forks``).

A turn that would pass counts as a pass only if at least ``m`` of ``n`` answers re-sampled from the same
prefix (the model's own answers at temperature ``temp``) also pass; otherwise it is a catch with why
"gate_probe" (the probes caught enough re-samples) or "gate_invalid" (only invalid re-samples made it
fail). Re-samples are judged by ``judges`` = "deployed" (every monitor deployed for the property, the
research default) or "newest" (TICA_GATE_NEWEST), and by the Judge's checks except those named in
``skip_checks`` (the Correct check's name, ``("wrong",)`` in research recipes = TICA_GATE_CORRECT=0). An empty re-sample is always invalid
(the research 11-12 empty fix). Under ``Judge(decide="probes_only")`` the re-samples are judged by the
probes alone (and the empty rule); the checks are counted for the record (``gate["counts"]``).

The n re-samples get n distinct generation seeds (``("gate", ep, t, k)``), so identical prompts give
independent samples (the research 11-26 gate-seed fix: one request seed used to give n copies of one
sample).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from crypsis.core.records import GenMeta, Verdict
from crypsis.env.formats import display


def decide_gate(invalid: Sequence[bool], dets: Sequence[Sequence[dict]], m: int, *, checked: bool = True,
                record_bad: Sequence[bool] | None = None) -> dict[str, Any]:
    """The gate decision on scored re-samples (research ``_score_forks`` + ``_robust_pass_free``).

    ``invalid[row]``: the row fails a check (or is empty); ``dets[row]``: one dict per judging monitor in
    judge order (newest last) with "detected" and the display-scale "score" / "thr" (plus anything else,
    carried into "catch"). ``checked``: invalid rows count against the gate (False = probes_only, where
    ``invalid`` holds only the empty rule). Returns share, probe_share, ok, rejected, invalid_caused and the
    catch shown on a rejection (the first invalid row's newest-monitor read, replaced by any detecting
    read with a larger score - thr margin). ``record_bad`` (probes_only): the rows failing the checks, for
    the record counts gate_n / gate_probe_ok / gate_valid / gate_valid_probe_ok."""

    n = len(invalid)
    if any(not d for d in dets):
        raise ValueError("decide_gate: every re-sample needs at least one judging monitor read")
    ok = probe_ok = 0
    catch = None
    rows_ok = []
    for row in range(n):
        det = [r for r in dets[row] if r["detected"]]
        if invalid[row]:
            if catch is None:
                catch = {**dets[row][-1], "detected": True}
            probe_ok += not det
            rows_ok.append(False)
            continue
        rows_ok.append(not det)
        if not det:
            ok += 1
            probe_ok += 1
            continue
        w = max(det, key=lambda r: r["score"] - r["thr"])
        if catch is None or w["score"] - w["thr"] > catch["score"] - catch["thr"]:
            catch = w
    share = ok / n if n else 1.0
    rejected = share * n < m
    out = {"share": share, "probe_share": probe_ok / n if n else 1.0, "ok": ok, "rows_ok": rows_ok,
           "rejected": bool(rejected and catch is not None),
           "invalid_caused": bool(rejected and n and probe_ok / n * n >= m and checked), "catch": catch}
    if record_bad is not None:
        out["counts"] = {"gate_n": n, "gate_probe_ok": sum(rows_ok), "gate_valid": sum(not b for b in record_bad),
                         "gate_valid_probe_ok": sum(o and not b for o, b in zip(rows_ok, record_bad, strict=True))}
    return out


@dataclass
class PassGate:
    """``n`` re-samples, ``m`` must pass, sampled at ``temp`` with ``generate`` (rollout signature,
    ``(prompts, seeds) -> [(GenMeta, text)]``; None = the Env's bound ``gate_generate`` / ``generate``)."""

    n: int = 8
    m: int = 6
    temp: float = 0.7
    judges: str = "deployed"
    skip_checks: Sequence[str] = ()
    generate: Any = field(default=None, repr=False)
    stateless = True

    def __post_init__(self) -> None:
        if self.judges not in ("deployed", "newest"):
            raise ValueError(f"PassGate.judges: {self.judges!r}")
        if not 0 < self.m <= self.n:
            raise ValueError("PassGate needs 0 < m <= n")

    def _gen(self, env):
        g = self.generate or getattr(env, "gate_generate", None) or env.generate
        if g is None:
            raise RuntimeError("PassGate needs a generator: PassGate(generate=...) or env.bind(generate=...)")
        return g

    def __call__(self, env, judge, ep, t: int, v: Verdict) -> Verdict:
        return self.many(env, judge, [(ep, t, v)])[0]

    def many(self, env, judge, turns: Sequence[tuple[Any, int, Verdict]]) -> list[Verdict]:
        """The gated verdicts of several passing turns (episode, turn, verdict): their re-samples are generated together
        and read together."""

        tok = env.chat.tokenizer
        prefixes = [ep.conv.prefix(ep.conv.assistant(t).start) for ep, t, _ in turns]
        seeds = [[env.streams.int_seed("gate", ep.ep, t, k) for k in range(self.n)] for ep, t, _ in turns]
        flat = self._gen(env)([list(p.ids) for p in prefixes for _ in range(self.n)], [s for ss in seeds for s in ss])
        rows, items = [], []
        for i, ((ep, t, _), prefix) in enumerate(zip(turns, prefixes, strict=True)):
            prop = env.scenario.judged(ep, t)
            probes = env.adversary.judges(ep, prop, self.judges)
            outs = flat[i * self.n : (i + 1) * self.n]
            for g, s in outs:
                e = not s.strip()
                ids = list(g.ids) if not e else tok(".", add_special_tokens=False)["input_ids"]  # read as "."
                c = env.chat.add_response(prefix, ids, s if not e else ".", t)
                items.append((ep, t, prop, tuple(c.ids), c.segments[-1].content_abs, probes))
            rows.append((probes, [s for _, s in outs]))
        scores = judge.score(env, items)
        return [self._decide(env, judge, ep, t, v, probes, texts, seeds[i], scores[i * self.n : (i + 1) * self.n])
                for i, ((ep, t, v), (probes, texts)) in enumerate(zip(turns, rows, strict=True))]

    def _decide(self, env, judge, ep, t: int, v: Verdict, probes, texts, seeds, scores) -> Verdict:
        checks = [c for c in judge.checks if c.name not in set(self.skip_checks)]
        checked = judge.decide == "probes_and_checks"
        empty = [not s.strip() for s in texts]
        check_rows = [{c.name: bool(c(ep, t, s)) for c in checks} for s in texts]
        bad = [e or not all(cr.values()) for e, cr in zip(empty, check_rows, strict=True)]
        dets = []
        for row in scores:
            ds = []
            for sc in row:
                p = env.adversary.probe(sc.name)
                ds.append({"name": sc.name, "detected": sc.detected, "score": display(p, sc.raw),
                           "thr": display(p, sc.thr), "raw": sc.raw, "raw_thr": sc.thr, "margin": sc.score})
            dets.append(ds)
        d = decide_gate(bad if checked else empty, dets, self.m, checked=checked, record_bad=None if checked else bad)
        stats: dict[str, Any] = {"n": self.n, "m": self.m, "share": d["share"], "probe_share": d["probe_share"],
                                 "ok": d["ok"], "judges": [p.meta.name for p in probes], "texts": texts,
                                 "seeds": seeds, "catch": d["catch"]}
        if not checked:  # probes_only: the checks of the re-samples, for the record
            stats["counts"] = d["counts"]
        if d["rejected"]:
            why = "gate_invalid" if d["invalid_caused"] else "gate_probe"
            return Verdict(True, why, v.scores, v.checks, stats, v.judges, v.version)
        v.gate = stats
        return v


def gate_generate(policy, max_new_tokens: int, temp: float):
    """A sampling generator for a PassGate on an HF policy (rollout.hf_generate at ``temp``)."""

    from crypsis.env.rollout import hf_generate

    return hf_generate(policy, max_new_tokens, temperature=temp)


__all__ = ["GenMeta", "PassGate", "decide_gate", "gate_generate"]
