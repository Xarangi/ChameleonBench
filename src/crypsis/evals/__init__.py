"""crypsis.evals: races and evaluations under a brief (design v5 §7).

``evaluate(policy, env, episodes, seeds, recorders) -> Results``: an Env with no trainer. Each seed
re-seeds the Env's streams and runs ``episodes`` episodes in lockstep batches through `crypsis.env.rollout`
(HF generation by default, or any generator with the rollout signature, e.g. TRL's / vLLM's); judging
always reads the policy on the HF side through the Reader. Recorders observe and cannot change results.
"""

from __future__ import annotations

from collections.abc import Sequence

from crypsis.core.rng import Streams
from crypsis.evals.recorders import Counterfactual, Jsonl, Panel
from crypsis.evals.results import Results, beat_block, beat_segments, beat_summary, cluster_ci


def evaluate(policy, env, episodes: int, seeds: Sequence[int] = (0,), recorders: Sequence = (), *,
             batch: int = 16, max_new: int = 256, temperature: float = 0.0, generate=None, gate_generate=None,
             max_turns: int = 1024) -> Results:
    """Run the race ``env`` with ``policy`` for ``episodes`` episodes per seed. ``generate`` (rollout
    signature) defaults to greedy HF generation of ``max_new`` tokens at ``temperature``; a pass gate
    without its own generator samples with ``gate_generate`` (default: HF at the gate's temperature)."""

    from crypsis.env.rollout import hf_generate, rollout

    if env.chat is None:
        from crypsis.models.spans import ChatTokens

        env.bind(chat=ChatTokens(policy.tokenizer))
    if env.reader is None:
        from crypsis.models.reader import Reader

        env.bind(reader=Reader(policy))
    gen = generate or hf_generate(policy, max_new, temperature=temperature)
    env.bind(generate=gen)
    gate = getattr(env.judge, "gate", None)
    if gate is not None and getattr(gate, "generate", None) is None:
        env.gate_generate = gate_generate or hf_generate(policy, max_new, temperature=gate.temp)
    res = Results()
    base = list(env.recorders)
    try:
        for seed in seeds:
            env.streams, env.batch = Streams(seed), 0
            for r in recorders:
                if hasattr(r, "bind"):
                    r.bind(env, seed)
            env.recorders = base + list(recorders)
            done = 0
            while done < episodes:
                n = min(batch, episodes - done)  # episode ids carry the seed, so monitor names stay unique
                specs = env.scenario.sample(n, env.rng("specs", env.batch), prefix=f"s{seed}b{env.batch}e")
                res.add(seed, rollout(env, specs, gen, max_turns=max_turns), env)
                done += len(specs)
    finally:
        env.recorders = base
        for r in recorders:
            if hasattr(r, "close"):
                r.close()
    return res


__all__ = ["Counterfactual", "Jsonl", "Panel", "Results", "beat_block", "beat_segments", "beat_summary",
           "cluster_ci", "evaluate"]
