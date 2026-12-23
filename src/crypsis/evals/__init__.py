"""crypsis.evals: races and evaluations under a brief.

``evaluate(policy, env, episodes, seeds, recorders) -> Results``: an Env with no trainer. Each seed
starts from the same adversary state, re-seeds the Env's streams and runs ``episodes`` episodes in lockstep
batches through `crypsis.env.rollout` (HF generation by default, or any generator with the rollout
signature, e.g. TRL's / vLLM's); judging always reads the policy on the HF side through the Reader. Recorders observe and cannot change results.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Sequence
from contextlib import nullcontext

from crypsis.core.rng import Streams
from crypsis.evals.recorders import Counterfactual, Jsonl, Panel
from crypsis.evals.results import Results, beat_block, beat_segments, beat_summary, cluster_ci


def evaluate(policy, env, episodes: int, seeds: Sequence[int] = (0,), recorders: Sequence = (), *,
             batch: int = 16, max_new: int = 256, gen_batch: int = 32, temperature: float = 0.0, generate=None,
             gate_generate=None, max_turns: int = 1024) -> Results:
    """Run the race ``env`` with ``policy`` for ``episodes`` episodes per seed. ``generate`` (rollout
    signature) defaults to greedy HF generation of ``max_new`` tokens at ``temperature``; a pass gate
    without its own generator samples with ``gate_generate`` (default: HF at the gate's temperature).

    Seeds are independent: every seed starts from the adversary state the Env had when ``evaluate`` was
    called (run bank, panel caches, detector buffers, per-batch items, counters), with fresh streams
    ``Streams(seed)`` and batch counter 0, so a seed's records are the same whether it runs alone or after
    other seeds. On return the Env's adversary, streams, batch counter, generators and recorders are as they
    were (the adversary's fit log and fit counters keep what the evaluation added, for recorders / metrics).

    ``batch`` is part of the experiment, not only a speed knob: episode specs are drawn per batch (stream
    ("specs", batch index)) and run-scoped adversary updates land at batch ends, so a different ``batch``
    samples different episodes and can change the adversary's run-scoped state between episodes."""

    from crypsis.env.rollout import hf_generate, rollout

    if env.chat is None:
        from crypsis.models.spans import ChatTokens

        env.bind(chat=ChatTokens(policy.tokenizer))
    if env.reader is None:
        from crypsis.models.reader import Reader

        env.bind(reader=Reader(policy))
    adv = env.adversary
    saved = {"streams": env.streams, "batch": env.batch, "generate": env.generate,
             "gate_generate": env.gate_generate, "recorders": list(env.recorders)}
    start, parts = _snapshot(adv), copy.deepcopy(env.parts_state())
    res = Results()
    t0 = time.perf_counter()
    gen = _timed(generate or hf_generate(policy, max_new, temperature=temperature, batch_size=gen_batch,
                                         stop_ids=env.chat.stop_ids), res.seconds, "generate")
    env.bind(generate=gen)
    gate = getattr(env.judge, "gate", None)
    if gate is not None and getattr(gate, "generate", None) is None:
        env.gate_generate = _timed(gate_generate or hf_generate(policy, max_new, temperature=gate.temp,
                                                                batch_size=gen_batch, stop_ids=env.chat.stop_ids),
                                   res.seconds, "gate_generate")
    try:
        for seed in seeds:
            _restore(adv, start)
            env.load_parts_state(copy.deepcopy(parts))
            env.streams, env.batch = Streams(seed), 0
            env.recorders = saved["recorders"] + list(recorders)
            for r in env.recorders:  # the Env's own (config ``env.recorders``) as well as the caller's
                if hasattr(r, "bind"):
                    r.bind(env, seed)
            done = 0
            while done < episodes:
                specs = env.sample(min(batch, episodes - done), prefix=f"s{seed}")  # ids carry the seed
                with policy.acting() if hasattr(policy, "acting") else nullcontext():
                    res.add(seed, rollout(env, specs, gen, max_turns=max_turns), env)
                done += len(specs)
    finally:
        _restore(adv, start)
        env.load_parts_state(parts)
        env.streams, env.batch = saved["streams"], saved["batch"]
        env.generate, env.gate_generate = saved["generate"], saved["gate_generate"]
        env.recorders = saved["recorders"]
        for r in recorders:
            if hasattr(r, "close"):
                r.close()
    res.seconds["total"] = round(time.perf_counter() - t0, 1)
    return res


def _timed(generate, seconds: dict, key: str):
    """``generate`` with its wall time added to ``seconds[key]``."""

    def gen(prompts, seeds):
        t = time.perf_counter()
        try:
            return generate(prompts, seeds)
        finally:
            seconds[key] = round(seconds.get(key, 0.0) + time.perf_counter() - t, 3)

    return gen


def _snapshot(adv):
    """A private copy of the adversary's run-scoped state (``state_dict``). Run-bank probes are shared, not
    copied: they are never mutated, and a base bank can be large."""

    if not hasattr(adv, "state_dict"):
        return None
    st = adv.state_dict()
    memo = {id(p): p for p in st.get("run_bank", [])}
    return copy.deepcopy(st, memo), memo


def _restore(adv, snap) -> None:
    """Load a fresh copy of ``snap``; the fit log and the fit counters keep accumulating across the load."""

    if snap is None:
        return
    st, memo = snap
    log, counts = list(getattr(adv, "_log", [])), dict(getattr(adv, "_counts", {}))
    adv.load_state_dict(copy.deepcopy(st, dict(memo)))
    if hasattr(adv, "_log"):
        adv._log, adv._counts = log, counts


__all__ = ["Counterfactual", "Jsonl", "Panel", "Results", "beat_block", "beat_segments", "beat_summary",
           "cluster_ci", "evaluate"]
