"""Races (evaluations) of the current model, and what every stage needs to run one: the chat tokenizer, the
reader and the Env binding of a built config. Used by the eval stage and by the training backends' periodic
evals."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

from crypsis.core.io import write_text_atomic


def record_cfg(built) -> dict:
    return dataclasses.asdict(built.record)


def chat_of(built, policy):
    from crypsis.models.spans import ChatTokens

    if built.chat_tokens is not None:
        return built.chat_tokens
    stop = tuple(dict.fromkeys([*built.chat.stop_ids, *sorted(policy.eos_ids)]))  # as load_policy does
    return ChatTokens(policy.tokenizer, template_kwargs=dict(built.chat.template_kwargs), stop_ids=stop,
                      gen_prefix=built.chat.gen_prefix)


def reader_of(built, policy):
    from crypsis.models.reader import Reader

    return Reader(policy, batch_size=int(built.perf.read_batch or 16),
                  share_prefix=built.perf.share_prefix, grad_tokens=built.perf.grad_tokens)


def bind_env(env, built, policy):
    env.bind(chat=chat_of(built, policy), reader=reader_of(built, policy))
    if built.perf.probe_cache and env.adversary is not None:
        from crypsis.probes.cache import ProbeCache

        for f in env.adversary.fitters():
            if hasattr(f, "cache"):
                f.cache = ProbeCache(built.perf.probe_cache)
    if built.record.text == "none":  # a trigger's window of past conversations stays out of checkpoints
        for trig in getattr(env.adversary, "refit", None) or ():
            if hasattr(trig, "save_items"):
                trig.save_items = False
    return env


def barrier(world: int) -> None:
    if world > 1:
        from accelerate import PartialState

        PartialState().wait_for_everyone()


def summarize(res, quote_errors: bool = True) -> dict:
    """`Results.summary()` (beat blocks for multi-turn races, pass rates for single-turn ones, why, validity,
    per-check rates) plus beat by concept for multi-turn races. A failing table is recorded as an error and
    never loses the episodes' records."""

    try:
        out: dict[str, Any] = dict(res.summary())
        if "beat" in out:
            out["beat_by_concept"] = res.beat(by="concept")
    except Exception as e:  # noqa: BLE001
        out = {"error": repr(e) if quote_errors else type(e).__name__}
    return json.loads(json.dumps(out, default=str))


def run_races(built, policy, rd, session, rank, world, *, tag: str | None = None, step: int | None = None,
              callback=None, missing_only: bool = False) -> dict[str, dict]:
    """Every race of ``built.eval.races`` with ``policy`` on rank 0 (other ranks wait): a fresh Env per race, a
    run recorder into ``evals/<race>[@tag][@step]``, ``summary.json`` there and one ``eval`` event. A race is one
    sequential process (its adversary state runs across batches), so it is not split over ranks.
    ``missing_only``: skip races whose summary is already there. Returns {race: summary} on rank 0, {} elsewhere."""

    from crypsis.config.build import race_env
    from crypsis.evals import evaluate
    from crypsis.runs import RunRecorder

    out = {}
    if rank == 0:
        for name, race in built.eval.races.items():
            sub = "@".join(x for x in (name, tag, None if step is None else str(step)) if x)
            d = rd.sub("evals", sub)
            if missing_only and (d.path / "summary.json").is_file():
                continue
            env = bind_env(race_env(built, name, race), built, policy)
            rec = RunRecorder(d, session, 0, record_cfg(built), context={"race": name, "step_trained": step})
            res = evaluate(policy, env, race.episodes, list(race.seeds), recorders=[rec.attach(env)],
                           batch=race.batch, max_new=race.max_new, temperature=race.temperature)
            rec.close()
            summ = {"race": name, "tag": tag, "step": step, "episodes": race.episodes, "seeds": list(race.seeds),
                    **summarize(res, rd.quote_errors)}
            write_text_atomic(d.path / "summary.json", json.dumps(summ, indent=1, default=str))
            if callback is not None:
                callback.log_eval(name, summ, step=step, path=str(d.path))  # event + mirror
            else:
                rd.event("eval", name=name, step=step, tag=tag, path=str(d.path), summary=summ)
            out[name] = summ
    barrier(world)
    return out
