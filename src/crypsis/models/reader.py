"""The Reader: the one way to touch activations or logits.

``Reader(policy).read(requests, grad)`` answers `ReadRequest`s (Hidden / Logprobs / Logits over a token span of
a token stream, under the current or the reference (adapter-off) view) with `ReadResult`s, in request order.

- Requests with equal (ids, view) share one forward, and a request whose ids begin another's is answered from that
  longer row (the models are causal): the turns of an episode cost one pass over the episode. Rows are right-padded with an attention mask, so the
  states of real tokens do not depend on the batch (up to kernel numerics).
- Layer L is the output of decoder block L (= HF ``output_hidden_states[L + 1]`` for L < n_layers - 1; for the
  last block HF reports the post-norm state instead, the Reader the block output), read by a forward hook.
- When a forward needs no logits, it stops right after the deepest requested block (a hook raises a private
  exception, so this works for every architecture). Otherwise the LM head's input (post-norm hidden states) is
  taken by a pre-hook and the head is applied only at the positions that score span tokens; Logprobs go
  through the chunked `chunked_nll` (recomputed in backward), so [T, V] logits never exist for them. Logit
  soft-capping (Gemma) is applied as the model applies it.
- grad=False runs under no_grad; grad=True keeps the graph to the trainable (LoRA) parameters.
- ``capture(layers)`` taps forwards someone else runs (TRL's loss forward): block outputs [B, T, d] with grad.
  Hooks skip calls made inside a backward pass, so gradient checkpointing's recompute does not overwrite or
  double-count them (non-reentrant checkpointing; with ``use_reentrant=True`` the first forward runs without
  grad and the captured states carry none).

Numerics: Qwen3.5's linear-attention layers run the fla kernel in no-grad passes and the torch fallback in
grad passes unless ``fla_grad`` is on (`crypsis.models.policy.configure_linear_attention`), so a grad=True read
and a grad=False read of the same request differ at kernel-rounding level (e.g. a KL between a no-grad
reference read and a grad policy read is not exactly 0 at initialisation).

Shared prefixes: no-grad Hidden reads of token streams that begin alike (the forks of a refit: one conversation,
many answers) run the common part once and only the rest of each row against copies of its cache. Equal to the plain
read up to kernel rounding; ``share_prefix=False`` turns it off.

Not handled: models that scale logits by other config fields (e.g. Cohere ``logit_scale``); cache reuse from one
turn's read to the next.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING

import torch

from crypsis.core.records import Hidden, Logits, Logprobs, ReadRequest, ReadResult

if TYPE_CHECKING:
    from crypsis.models.policy import Policy


def chunked_nll(head, h: torch.Tensor, tok: torch.Tensor, chunk: int,
                softcap: float | None = None) -> torch.Tensor:
    """Per-token NLL [n] of targets ``tok`` [n] from the LM head's inputs ``h`` [n, d] (post-norm states at
    the predicting positions), ``chunk`` positions at a time, so the [n, V] log-probs never exist at once.
    With grad, each chunk's logits are recomputed in backward (non-reentrant checkpoint). softcap: the
    model's final-logit soft-capping (Gemma-4), applied as its forward does."""

    from torch.utils.checkpoint import checkpoint

    def part(hc, tc):
        logits = head(hc).float()
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        return -torch.log_softmax(logits, -1).gather(-1, tc[:, None])[:, 0]

    n = h.shape[0]
    step = chunk if chunk > 0 else max(n, 1)
    out = []
    for a in range(0, n, step):
        hc, tc = h[a: a + step], tok[a: a + step]
        out.append(checkpoint(part, hc, tc, use_reentrant=False)
                   if torch.is_grad_enabled() and h.requires_grad else part(hc, tc))
    return torch.cat(out) if out else h.new_zeros(0, dtype=torch.float32)


def topk_kl(lp: torch.Tensor, ref: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Per-token KL(ref || policy) between the coarse-grained distributions {ref top-k tokens, one tail
    bucket}. lp: policy log-probs [n, V] (with grad); ref = (top-k ids [n, k], their log-probs [n, k], log of
    the remaining tail mass [n]), e.g. from a reference-view `Logits` read with topk. <= the full KL
    (data-processing inequality), = it when the tail is empty."""

    i, v, tail = ref
    lpk = lp.gather(-1, i)
    p_tail = torch.log1p(-lpk.exp().sum(-1).clamp(max=1 - 1e-6))
    return (v.exp() * (v - lpk)).sum(-1) + tail.exp() * (tail - p_tail)


class _Stop(Exception):
    """Raised by the deepest hook to end a forward early."""


def _in_backward() -> bool:
    return torch._C._current_graph_task_id() != -1


class Capture(dict):
    """layer -> [B, T, d] block output of the latest forward inside ``Reader.capture``; ``calls[layer]``
    counts captured (forward-pass) calls."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: dict[int, int] = {}


def _pool(h: torch.Tensor, pool: str) -> torch.Tensor:
    if pool == "mean":
        return h.mean(0)
    if pool == "last":
        return h[-1]
    if pool == "max":
        return h.max(0).values
    if pool == "tokens":
        return h
    raise ValueError(f"unknown pool {pool!r}")


class LazyLogits:
    """The log-probs of a span, computed where they are used: ``map(fn, *xs)`` calls ``fn(log-probs [m, V], *x[m])``
    on chunks of positions and concatenates the results. With grad each chunk is recomputed in backward."""

    def __init__(self, head, h: torch.Tensor, softcap: float | None, chunk: int) -> None:
        self.head, self.h, self.softcap, self.chunk = head, h, softcap, chunk if chunk > 0 else max(len(h), 1)

    def map(self, fn: Callable[..., torch.Tensor], *xs: torch.Tensor) -> torch.Tensor:
        from torch.utils.checkpoint import checkpoint

        def part(h, *x):
            lg = self.head(h).float()
            if self.softcap:
                lg = torch.tanh(lg / self.softcap) * self.softcap
            return fn(torch.log_softmax(lg, -1), *x)

        grad = torch.is_grad_enabled() and self.h.requires_grad
        out = []
        for a in range(0, len(self.h), self.chunk):
            c = [x[a: a + self.chunk] for x in (self.h, *xs)]
            out.append(checkpoint(part, *c, use_reentrant=False) if grad else part(*c))
        return torch.cat(out)


def common_prefix(a: tuple, b: tuple, limit: int) -> int:
    """Length of the common prefix of two token streams, at most ``limit``."""

    lo, hi = 0, min(len(a), len(b), limit)
    while lo < hi:  # slice comparisons run in C: a bisection beats a Python loop over thousands of tokens
        mid = (lo + hi + 1) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


class Reader:
    """Reads a Policy's activations / log-probs over token spans.

    batch_size: distinct (ids, view) rows per forward. version: callable giving the weight version stamped
    on results (default: ``policy.weights_version``). lm_chunk: positions per chunk of the Logprobs head.
    share_prefix: run a prefix shared by no-grad Hidden reads once (module docstring); min_prefix: the shortest
    one worth it. grad_tokens: tokens (padding included) per forward of a grad read, at least one row: a layer's
    backward needs memory for the whole batch, and an unpadded row needs no attention mask.
    """

    def __init__(self, policy: Policy, *, batch_size: int = 8, version: Callable[[], int] | None = None,
                 lm_chunk: int = 1024, share_prefix: bool = True, min_prefix: int = 64,
                 grad_tokens: int = 8192) -> None:
        self.policy = policy
        self.batch_size = batch_size
        self.version = version or (lambda: policy.weights_version)
        self.lm_chunk = lm_chunk
        self.share_prefix = share_prefix
        self.min_prefix = min_prefix
        self.grad_tokens = grad_tokens

    # ------------------------------------------------------------------------------ hooks
    @contextmanager
    def _hooks(self, layers: Iterable[int], store: dict, calls: dict | None = None,
               stop: int | None = None):
        blocks = self.policy.layers
        handles = []
        for L in sorted(set(layers)):

            def hook(_mod, _inp, out, L=L):
                if _in_backward():  # gradient-checkpoint recompute
                    return
                store[L] = out[0] if isinstance(out, tuple) else out
                if calls is not None:
                    calls[L] = calls.get(L, 0) + 1
                if L == stop:
                    raise _Stop

            handles.append(blocks[L].register_forward_hook(hook))
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    @contextmanager
    def capture(self, layers: Iterable[int]):
        """``with reader.capture([L, ...]) as cap: model(**batch)`` -> ``cap[L]`` is [B, T, d] with grad.
        Hooks are removed on exit; run backward inside the block or after, either is safe."""

        cap = Capture()
        with self._hooks(layers, cap, cap.calls):
            yield cap

    @contextmanager
    def _head_input(self, box: dict):
        """The LM head's input (post-norm states, all positions) goes to box["h"]; the model's own head call
        sees only the last position. Later calls (our chunked head) pass through."""

        head = self.policy.model.get_output_embeddings()

        def pre(_mod, args):
            if "h" in box:
                return None
            box["h"] = args[0]
            return (args[0][:, -1:],)

        handle = head.register_forward_pre_hook(pre)
        try:
            yield head
        finally:
            handle.remove()

    # ------------------------------------------------------------------------------ reads
    def _check(self, r: ReadRequest) -> None:
        s, e = r.span
        if not 0 <= s < e <= len(r.ids):
            raise ValueError(f"span {r.span} out of range for {len(r.ids)} ids")
        if r.view not in ("current", "reference"):
            raise ValueError(f"unknown view {r.view!r}")
        if isinstance(r.what, Hidden):
            n = len(self.policy.layers)
            if not r.what.layers or any(not 0 <= L < n for L in r.what.layers):
                raise ValueError(f"layers {r.what.layers} not in [0, {n})")
            if r.what.pool not in ("mean", "last", "max", "tokens"):
                raise ValueError(f"unknown pool {r.what.pool!r}")
        elif isinstance(r.what, (Logprobs, Logits)):
            if s < 1:
                raise ValueError("Logprobs / Logits need span start >= 1 (token i is scored from i - 1)")
        else:
            raise TypeError(f"unknown read {r.what!r}")

    def read(self, requests: list[ReadRequest], grad: bool = False) -> list[ReadResult]:
        """Results in request order; each carries the weight version at call time."""

        for r in requests:
            self._check(r)
        version = self.version()
        groups: dict[tuple, list[int]] = {}
        for i, r in enumerate(requests):
            groups.setdefault((tuple(r.ids), r.view), []).append(i)
        out: list[ReadResult | None] = [None] * len(requests)
        for view in ("current", "reference"):
            keys = self._fold(groups, view)
            # training mode: gradient checkpointing drops the cache, so nothing is shared there
            if self.share_prefix and not grad and not self.policy.model.training:
                for n, family in self._families(keys, groups, requests):
                    cache = self._run_prefix(view, family[0][0][:n], family, groups, requests)
                    if cache is None:
                        continue
                    self._batches(view, family, groups, requests, out, grad, version, n, cache)
                    done = set(family)
                    keys = [k for k in keys if k not in done]
            self._batches(view, keys, groups, requests, out, grad, version)
        return out  # type: ignore[return-value]

    @staticmethod
    def _fold(groups, view) -> list:
        """The rows to run for ``view``. A row whose ids begin another row's hands its requests to that one."""

        keys = sorted(k for k in groups if k[1] == view)
        out: list = []
        for k in reversed(keys):  # in sorted order everything that extends k follows it directly
            if out and len(out[-1][0]) > len(k[0]) and out[-1][0][: len(k[0])] == k[0]:
                groups[out[-1]] = groups[out[-1]] + groups.pop(k)
            else:
                out.append(k)
        return out

    def _batches(self, view, keys, groups, requests, out, grad, version, skip: int = 0, cache=None) -> None:
        keys = sorted(keys, key=lambda k: -len(k[0]))
        a = 0
        while a < len(keys):
            n = self.batch_size
            if grad and view != "reference":
                n = min(n, max(1, self.grad_tokens // len(keys[a][0])))  # keys[a] is the longest row left
            self._forward(view, [(k[0], groups[k]) for k in keys[a: a + n]], requests, out, grad, version, skip, cache)
            a += n

    def _families(self, keys, groups, requests) -> list[tuple[int, list]]:
        """(prefix length, keys) of the rows worth reading from a shared prefix: at least two rows whose common
        part, ending before every span, is ``min_prefix`` tokens or more and at least half of each row."""

        start = {}
        for k in keys:
            rs = [requests[i] for i in groups[k]]
            if all(isinstance(r.what, Hidden) for r in rs):
                start[k] = min(r.span[0] for r in rs)
        out: list[tuple[int, list]] = []
        fam: list = []
        n = 0
        for k in sorted(start):  # rows that begin alike are neighbours
            m = common_prefix(fam[0][0], k[0], min(n, start[k])) if fam else 0
            if fam and m >= self.min_prefix and 2 * m >= max(len(x[0]) for x in (*fam, k)):
                fam.append(k)
                n = m
                continue
            out.append((n, fam))
            fam, n = [k], start[k]
        out.append((n, fam))
        return [(n, f) for n, f in out if len(f) > 1]

    def _run_prefix(self, view, prefix, family, groups, requests):
        """The cache after ``prefix`` (filled up to the deepest layer the family reads). None when it does not hold
        the prefix length (e.g. only recurrent layers ran): the family is then read the plain way."""

        from transformers import DynamicCache

        pol = self.policy
        stop = max(L for k in family for i in groups[k] for L in requests[i].what.layers)
        cache = DynamicCache(config=pol.model.config)
        with torch.no_grad(), (pol.reference() if view == "reference" else nullcontext()), \
                self._hooks([stop], {}, stop=stop):
            try:
                pol.model(input_ids=torch.tensor([prefix], device=pol.device), past_key_values=cache, use_cache=True,
                          logits_to_keep=1)
            except _Stop:
                pass
        return cache if cache.get_seq_length() == len(prefix) else None

    def _forward(self, view: str, rows: list[tuple[tuple[int, ...], list[int]]], requests: list[ReadRequest],
                 out: list, grad: bool, version: int, skip: int = 0, cache=None) -> None:
        """One batch. ``skip`` > 0: ``cache`` (one row, left unchanged) already holds the first ``skip`` tokens of
        every row."""

        pol = self.policy
        reqs = [(r, requests[i], i) for r, (_, idx) in enumerate(rows) for i in idx]
        layers = sorted({L for _, q, _ in reqs if isinstance(q.what, Hidden) for L in q.what.layers})
        need_head = any(not isinstance(q.what, Hidden) for _, q, _ in reqs)
        T = max(len(ids) for ids, _ in rows) - skip
        pad = pol.tokenizer.pad_token_id or 0
        ids = torch.full((len(rows), T), pad, dtype=torch.long)
        att = torch.zeros((len(rows), skip + T), dtype=torch.long)
        for r, (seq, _) in enumerate(rows):
            ids[r, : len(seq) - skip] = torch.tensor(seq[skip:], dtype=torch.long)
            att[r, : len(seq)] = 1
        ids, att = ids.to(pol.device), att.to(pol.device)
        if cache is not None:
            cache = copy.deepcopy(cache)
            cache.reorder_cache(torch.zeros(len(rows), dtype=torch.long, device=pol.device))
        store: dict[int, torch.Tensor] = {}
        box: dict = {}
        # the reference (adapter-off) view has no trainable parameters, so it never keeps a graph: with gradient
        # checkpointing (inputs made to require grad) a graph built under the adapter-off view would be recomputed
        # in backward with the adapter on, a different computation (torch CheckpointError)
        with (nullcontext() if grad and view != "reference" else torch.no_grad()), \
                (pol.reference() if view == "reference" else nullcontext()), \
                self._hooks(layers, store, stop=None if need_head else max(layers)), \
                (self._head_input(box) if need_head else nullcontext()) as head:
            try:
                pol.model(input_ids=ids, attention_mask=att, use_cache=cache is not None, past_key_values=cache,
                          logits_to_keep=0 if need_head else 1)
            except _Stop:
                pass
            lp_reqs = []
            for r, q, i in reqs:
                res = ReadResult(request=q, version=version)
                s, e = q.span[0] - skip, q.span[1] - skip
                if isinstance(q.what, Hidden):
                    res.hidden = {L: _pool(store[L][r, s:e].float(), q.what.pool) for L in q.what.layers}
                elif isinstance(q.what, Logprobs):
                    lp_reqs.append((r, s, e, res))
                elif q.what.lazy:
                    res.logits = LazyLogits(head, box["h"][r, s - 1: e - 1], pol.logit_softcap, self.lm_chunk)
                else:
                    lg = head(box["h"][r, s - 1: e - 1]).float()
                    if pol.logit_softcap:
                        lg = torch.tanh(lg / pol.logit_softcap) * pol.logit_softcap
                    lp = torch.log_softmax(lg, -1)
                    res.logits = tuple(lp.topk(q.what.topk, -1)) if q.what.topk else lp
                out[i] = res
            if lp_reqs:
                h = torch.cat([box["h"][r, s - 1: e - 1] for r, s, e, _ in lp_reqs])
                tok = torch.cat([ids[r, s:e] for r, s, e, _ in lp_reqs])
                counts = [e - s for _, s, e, _ in lp_reqs]
                nll = chunked_nll(head, h, tok, self.lm_chunk, pol.logit_softcap)
                for (_, _, _, res), x in zip(lp_reqs, torch.split(-nll, counts), strict=True):
                    res.logprobs = x
