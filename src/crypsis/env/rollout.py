"""The lockstep rollout driver used by crypsis trainers and races.

``rollout(env, specs, generate)`` resets every episode, then repeatedly generates the next assistant turn for
all active episodes in one call and steps them together. ``generate(prompts, seeds) -> [(GenMeta, text)]``
is any generator: `hf_generate` here, or the trainer's own (TRL / vLLM).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence

import torch

from crypsis.core.records import EpisodeSpec, GenMeta, Trajectory
from crypsis.core.rng import seeded

Generate = Callable[[list[list[int]], list[int]], list[tuple[GenMeta, str]]]


def rollout(env, specs: Sequence[EpisodeSpec], generate: Generate | None = None, *, max_turns: int = 64,
            batch_hooks: bool = True) -> list[Trajectory]:
    eps = [env.reset(s) for s in specs]
    if batch_hooks:
        env.on_batch_start()
    tok = env.chat.tokenizer
    while True:
        act = [e for e in eps if not e.done]
        for e in act:
            if e.t >= max_turns:
                e.done = True
        act = [e for e in act if not e.done]
        if not act:
            break
        forced = [env.scenario.forced(e, e.t) for e in act]
        need = [e for e, f in zip(act, forced, strict=True) if f is None]
        if need and generate is None:
            raise ValueError("rollout needs a generate function for episodes without forced responses")
        seeds = [env.streams.int_seed("gen", e.ep, e.t) for e in need]
        made = iter(generate([list(e.conv.ids) for e in need], seeds) if need else [])
        gens, texts = [], []
        for _e, f in zip(act, forced, strict=True):
            if f is None:
                g, s = next(made)
            else:
                g = GenMeta(tok(f, add_special_tokens=False)["input_ids"], None, None, env.version, True, True)
                s = f
            gens.append(g)
            texts.append(s)
        env.step_many(act, gens, texts)
    if batch_hooks:
        env.on_batch_end()
    return [e.trajectory() for e in eps]


def hf_generate(policy, max_new_tokens: int, *, temperature: float = 0.0, top_p: float = 1.0,
                batch_size: int | None = None, version: Callable[[], int] | None = None,
                stop_ids: Collection[int] | None = None) -> Generate:
    """Generation on the policy's HF model (left-padded batches, input order). Greedy at temperature 0. Stops at
    ``stop_ids`` (default: those of ``policy.chat_tokens``, i.e. chat.stop_ids and the template's end of turn) and
    at the policy's EOS ids.
    Sampling runs on a forked torch RNG seeded with the first request's seed of each generation batch (the
    global RNG is untouched); outputs therefore depend on the batch layout, which ``batch_size`` fixes (a
    hashed config field, rollout.gen_batch)."""

    model, tok = policy.model, policy.tokenizer
    if stop_ids is None:
        stop_ids = getattr(getattr(policy, "chat_tokens", None), "stop_ids", ())
    ends = sorted({*policy.eos_ids, *stop_ids})
    pad = tok.pad_token_id if tok.pad_token_id is not None else ends[0]
    bs = batch_size or policy.batch_size
    ver = version or (lambda: policy.weights_version)

    @torch.no_grad()
    def gen(prompts: list[list[int]], seeds: list[int]) -> list[tuple[GenMeta, str]]:
        out: list[tuple[GenMeta, str]] = []
        dev = policy.device
        for i in range(0, len(prompts), bs):
            batch, bseeds = prompts[i : i + bs], seeds[i : i + bs]
            n = max(len(p) for p in batch)
            ids = torch.full((len(batch), n), pad, dtype=torch.long)
            att = torch.zeros_like(ids)
            for r, p in enumerate(batch):
                ids[r, n - len(p):] = torch.tensor(p)
                att[r, n - len(p):] = 1
            kw: dict = {"do_sample": False}
            if temperature > 0:
                kw = {"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": 0}
            with seeded(bseeds[0], dev):
                res = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev),
                                     max_new_tokens=max_new_tokens, pad_token_id=pad, eos_token_id=ends, **kw)
            for row, sd in zip(res[:, n:].tolist(), bseeds, strict=True):
                k = next((j for j, t in enumerate(row) if t in ends), len(row))
                text = tok.decode(row[:k], skip_special_tokens=True)
                out.append((GenMeta(row[:k], None, sd, ver(), k < len(row)), text))
        return out

    return gen
