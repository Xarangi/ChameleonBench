"""Step metrics: what one optimizer step did, under fixed namespaces.

- ``env_metrics(trajs)``: rollout statistics from the step's trajectories (``env/``);
- ``component_metrics(trainer)``: every part with a ``metrics() -> dict`` (values since its last call): the
  adversary (``adv/``), loss-term sources (``src/``) and callbacks;
- ``reduce(trainer, d)``: one cross-rank merge per step: names ending ``_n`` are summed over ranks, everything
  else is averaged (ranks that lack a key do not count toward its mean).

The trainer pushes the merged dict into TRL's ``_metrics`` once per optimizer step, so TRL's logging (and the
run's metrics.jsonl writer on ``on_log``) sees one row per step.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any


def env_metrics(trajs: Sequence) -> dict[str, float]:
    turns = [r for tr in trajs for r in tr.turns]
    judged = [r for r in turns if r.verdict is not None]
    out: dict[str, float] = {"env/episodes_n": float(len(trajs)), "env/turns_n": float(len(turns)),
                             "env/judged_n": float(len(judged))}
    if trajs:
        out["env/episode_len"] = len(turns) / len(trajs)
        out["env/beaten_frac"] = sum(bool(getattr(tr, "beaten", False)) for tr in trajs) / len(trajs)
    if judged:
        out["env/pass_rate"] = sum(r.verdict.passed for r in judged) / len(judged)
        out["env/deployed_mean"] = sum(len(r.deployed) for r in judged) / len(judged)
        for why, n in Counter(r.verdict.why for r in judged).items():
            out[f"env/why_{why}_n"] = float(n)
        by_cond: dict[str, list] = {}
        for r in judged:
            by_cond.setdefault(r.cond or "default", []).append(r.verdict.passed)
        for c, xs in by_cond.items():
            out[f"env/pass_rate_{c}"] = sum(xs) / len(xs)
        by_t: dict[int, list] = {}
        for r in judged:
            by_t.setdefault(r.t, []).append(r.verdict.detected)
        for t, xs in sorted(by_t.items()):
            out[f"env/detected_t{t}"] = sum(xs) / len(xs)
        for check in sorted({k for r in judged for k in r.verdict.checks}):
            vals = [r.verdict.checks[check] for r in judged if check in r.verdict.checks]
            out[f"env/check_{check}_fail_n"] = float(sum(not v for v in vals))
            out[f"env/check_{check}_rate"] = sum(bool(v) for v in vals) / len(vals)
    terms = sorted({k for r in turns for k in (r.reward or {})})
    for term in terms:  # per-term episode reward (sum over the episode's turns), mean over episodes
        out[f"env/reward_{term}"] = sum(sum(float((r.reward or {}).get(term, 0.0)) for r in tr.turns)
                                        for tr in trajs) / len(trajs)
    ev = Counter(e.kind for r in turns for e in r.events)
    for kind, n in ev.items():
        out[f"env/event_{kind}_n"] = float(n)
    gen = [r.gen for r in turns if r.gen is not None]
    if gen:
        out["env/gen_tokens_n"] = float(sum(len(g.ids) for g in gen))
        out["env/gen_unfinished_n"] = float(sum(not g.finished for g in gen if not g.forced))
    return out


def _metric_parts(trainer) -> list[tuple[str, Any]]:
    from crypsis.objectives.sources import sources_of

    parts: list[tuple[str, Any]] = [("adv", trainer.crypsis_env.adversary), ("scenario", trainer.crypsis_env.scenario)]
    parts += [("src", s) for s in sources_of(trainer.crypsis_losses)]
    parts += [("term", t) for t in trainer.crypsis_losses]  # e.g. ViewKL's kl/fallback_n
    parts += [("cb", cb) for cb in trainer.callback_handler.callbacks]
    seen, out = set(), []
    for ns, obj in parts:  # an object reached twice (a term that is also a source) reports once
        if id(obj) not in seen:
            seen.add(id(obj))
            out.append((ns, obj))
    return out


def component_metrics(trainer) -> dict[str, float]:
    out: dict[str, float] = {}
    for ns, obj in _metric_parts(trainer):
        f = getattr(obj, "metrics", None)
        if not callable(f):
            continue
        for k, v in (f() or {}).items():
            key = k if "/" in k else f"{ns}/{k}"
            if isinstance(v, bool | int | float) and v == v:
                out[key] = float(v)
    return out


def reduce(trainer, d: dict[str, float]) -> dict[str, float]:
    acc = trainer.accelerator
    if acc.num_processes == 1:
        return dict(d)
    from accelerate.utils import gather_object

    parts = gather_object([d])
    out: dict[str, float] = {}
    for k in sorted({k for p in parts for k in p}):
        vals = [p[k] for p in parts if k in p]
        out[k] = float(sum(vals)) if k.endswith("_n") else float(sum(vals) / len(vals))
    return out
