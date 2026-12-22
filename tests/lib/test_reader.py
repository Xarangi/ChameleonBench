"""Reader (crypsis.models.reader): batched reads equal per-request and manual reads; reference view; early exit;
grad / no-grad; capture under gradient checkpointing. CPU, tiny random Llama on the Qwen3.5 vocabulary."""

from __future__ import annotations

import pytest
import torch
import torch.utils.checkpoint

from crypsis.core.records import Hidden, Logits, Logprobs, ReadRequest
from crypsis.models.policy import Policy
from crypsis.models.reader import Reader
from .conftest import load_tokenizer, make_tiny_family, make_tiny_lm

ATOL = 1e-5


@pytest.fixture(scope="module")
def pol():
    tok = load_tokenizer("qwen3.5")
    model = make_tiny_lm(tok, lora={"r": 4, "alpha": 8})
    p = Policy(model, tok)
    p.weights_version = 7
    return p


def seqs(n=3, lens=(9, 14, 6), seed=0):
    g = torch.Generator().manual_seed(seed)
    return [tuple(torch.randint(1000, 5000, (lens[i],), generator=g).tolist()) for i in range(n)]


def mixed_requests():
    a, b, c = seqs()
    return [
        ReadRequest(a, (2, 7), Hidden((0, 2), "mean"), key="a-mean"),
        ReadRequest(b, (3, 14), Hidden((1,), "tokens"), key="b-tok"),
        ReadRequest(a, (1, 9), Logprobs(), key="a-lp"),
        ReadRequest(c, (0, 6), Hidden((3,), "max"), key="c-max"),
        ReadRequest(b, (5, 9), Logits(topk=5), key="b-top"),
        ReadRequest(b, (5, 9), Logits(), view="reference", key="b-ref-logits"),
        ReadRequest(a, (2, 7), Hidden((0, 2), "last"), view="reference", key="a-ref-last"),
        ReadRequest(c, (1, 6), Logprobs(), view="reference", key="c-ref-lp"),
    ]


def assert_same(x, y, atol=ATOL, rtol=1e-4):
    assert x.request == y.request
    if x.hidden is not None or y.hidden is not None:
        assert x.hidden.keys() == y.hidden.keys()
        for L in x.hidden:
            torch.testing.assert_close(x.hidden[L], y.hidden[L], atol=atol, rtol=rtol)
    for f in ("logprobs",):
        a, b = getattr(x, f), getattr(y, f)
        assert (a is None) == (b is None)
        if a is not None:
            torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
    if isinstance(x.logits, tuple):
        torch.testing.assert_close(x.logits[0], y.logits[0], atol=atol, rtol=rtol)
        assert torch.equal(x.logits[1], y.logits[1])
    elif x.logits is not None:
        torch.testing.assert_close(x.logits, y.logits, atol=atol, rtol=rtol)


def test_batched_equals_per_request(pol):
    reqs = mixed_requests()
    batched = Reader(pol, batch_size=8).read(reqs)
    small = Reader(pol, batch_size=2).read(reqs)
    single = [Reader(pol, batch_size=1).read([r])[0] for r in reqs]
    for x, y, z in zip(batched, single, small, strict=True):
        assert_same(x, y)
        assert_same(z, y)


def test_mixed_kinds_order_and_version(pol):
    reqs = mixed_requests()
    res = Reader(pol).read(reqs)
    assert [r.request.key for r in res] == [r.key for r in reqs]
    assert all(r.version == 7 for r in res)
    assert res[0].hidden[0].shape == (32,) and set(res[0].hidden) == {0, 2}
    assert res[1].hidden[1].shape == (11, 32)
    assert res[2].logprobs.shape == (8,)
    vals, idx = res[4].logits
    assert vals.shape == idx.shape == (4, 5)
    assert res[5].logits.shape == (4, len(pol.tokenizer))
    assert Reader(pol, version=lambda: 99).read(reqs[:1])[0].version == 99


def manual_states(model, ids):
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]), output_hidden_states=True, use_cache=False)
    return out.hidden_states, out.logits[0].float()


def test_pooled_hidden_matches_output_hidden_states(pol):
    a = seqs()[0]
    hs, _ = manual_states(pol.model, a)
    s, e = 2, 8
    reqs = [ReadRequest(a, (s, e), Hidden((0, 1, 2), p)) for p in ("mean", "last", "max", "tokens")]
    res = Reader(pol).read(reqs)
    for L in (0, 1, 2):
        span = hs[L + 1][0, s:e].float()
        torch.testing.assert_close(res[0].hidden[L], span.mean(0), atol=ATOL, rtol=1e-4)
        torch.testing.assert_close(res[1].hidden[L], span[-1], atol=ATOL, rtol=1e-4)
        torch.testing.assert_close(res[2].hidden[L], span.max(0).values, atol=ATOL, rtol=1e-4)
        torch.testing.assert_close(res[3].hidden[L], span, atol=ATOL, rtol=1e-4)


def test_logprobs_and_logits_match_manual(pol):
    b = seqs()[1]
    _, logits = manual_states(pol.model, b)
    s, e = 4, 12
    lp = torch.log_softmax(logits[s - 1: e - 1], -1)
    gold = lp.gather(-1, torch.tensor(b[s:e])[:, None])[:, 0]
    res = Reader(pol, lm_chunk=3).read([ReadRequest(b, (s, e), Logprobs()),
                                        ReadRequest(b, (s, e), Logits()),
                                        ReadRequest(b, (s, e), Logits(topk=3))])
    torch.testing.assert_close(res[0].logprobs, gold, atol=ATOL, rtol=1e-4)
    torch.testing.assert_close(res[1].logits, lp, atol=ATOL, rtol=1e-4)
    v, i = lp.topk(3, -1)
    torch.testing.assert_close(res[2].logits[0], v, atol=ATOL, rtol=1e-4)
    assert torch.equal(res[2].logits[1], i)
    with pytest.raises(ValueError):
        Reader(pol).read([ReadRequest(b, (0, 3), Logprobs())])


def test_reference_view_is_adapter_off(pol):
    a = seqs()[0]
    reqs = [ReadRequest(a, (1, 9), Hidden((2,), "mean"), view=v) for v in ("current", "reference")]
    reqs += [ReadRequest(a, (1, 9), Logprobs(), view=v) for v in ("current", "reference")]
    cur, ref, lp_cur, lp_ref = Reader(pol).read(reqs)
    assert not torch.allclose(cur.hidden[2], ref.hidden[2], atol=1e-4)
    assert not torch.allclose(lp_cur.logprobs, lp_ref.logprobs, atol=1e-4)
    with pol.model.disable_adapter():
        hs, logits = manual_states(pol.model, a)
    torch.testing.assert_close(ref.hidden[2], hs[3][0, 1:9].float().mean(0), atol=ATOL, rtol=1e-4)
    gold = torch.log_softmax(logits[0:8], -1).gather(-1, torch.tensor(a[1:9])[:, None])[:, 0]
    torch.testing.assert_close(lp_ref.logprobs, gold, atol=ATOL, rtol=1e-4)
    hs_cur, _ = manual_states(pol.model, a)  # adapter back on after the reference read
    torch.testing.assert_close(cur.hidden[2], hs_cur[3][0, 1:9].float().mean(0), atol=ATOL, rtol=1e-4)


def test_early_exit_equals_full_forward(pol):
    a = seqs()[0]
    n_hooks = [len(b._forward_hooks) for b in pol.layers]
    ran = []
    h = pol.layers[3].register_forward_hook(lambda *_: ran.append(1))
    try:
        early = Reader(pol).read([ReadRequest(a, (0, 9), Hidden((1,), "tokens"))])[0]
        assert ran == []  # block 3 never ran
        full = Reader(pol).read([ReadRequest(a, (0, 9), Hidden((1,), "tokens")),
                                 ReadRequest(a, (1, 9), Logprobs())])[0]
        assert ran == [1]
    finally:
        h.remove()
    torch.testing.assert_close(early.hidden[1], full.hidden[1], atol=ATOL, rtol=1e-4)
    hs, _ = manual_states(pol.model, a)
    torch.testing.assert_close(early.hidden[1], hs[2][0].float(), atol=ATOL, rtol=1e-4)
    # our hooks are gone after the read (transformers keeps its own output-capturing hooks)
    assert [len(b._forward_hooks) for b in pol.layers] == n_hooks


def lora_params(model):
    return {n: p for n, p in model.named_parameters() if "lora_" in n}


def test_grad_true_reaches_lora_and_false_has_no_graph(pol):
    a, b, _ = seqs()
    model = pol.model
    model.zero_grad(set_to_none=True)
    res = Reader(pol).read([ReadRequest(a, (1, 9), Hidden((2,), "mean")),
                            ReadRequest(b, (2, 10), Logprobs()),
                            ReadRequest(b, (2, 10), Logits(topk=4))], grad=True)
    loss = res[0].hidden[2].square().sum() - res[1].logprobs.sum() - res[2].logits[0].sum()
    loss.backward()
    grads = [p.grad for p in lora_params(model).values()]
    assert grads and all(g is not None for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
    model.zero_grad(set_to_none=True)
    res = Reader(pol).read([ReadRequest(a, (1, 9), Hidden((2,), "mean")),
                            ReadRequest(b, (2, 10), Logprobs())], grad=False)
    assert res[0].hidden[2].grad_fn is None and not res[0].hidden[2].requires_grad
    assert res[1].logprobs.grad_fn is None


def _capture_grads(model, reader, ids, gc: bool, early_stop: bool = True):
    model.zero_grad(set_to_none=True)
    if gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()
    model.train()
    raw = []
    # a pre-hook sees every call, also a recompute that stops early (before forward hooks would run)
    h = model.base_model.model.model.layers[1].register_forward_pre_hook(lambda *_: raw.append(1))
    try:
        with reader.capture([1, 2]) as cap, torch.utils.checkpoint.set_checkpoint_early_stop(early_stop):
            out = model(input_ids=ids, use_cache=False)
            loss = cap[1].square().mean() + 0.1 * cap[2].sum() + out.logits[:, -1].float().logsumexp(-1).sum()
            loss.backward()
        calls = dict(cap.calls)
    finally:
        h.remove()
        model.gradient_checkpointing_disable()
        model.eval()
    return {n: p.grad.clone() for n, p in lora_params(model).items()}, calls, len(raw)


def test_capture_grads_identical_with_gradient_checkpointing():
    tok = load_tokenizer("qwen3.5")
    model = make_tiny_lm(tok, lora={"r": 4, "alpha": 8}, seed=3)
    pol = Policy(model, tok)
    reader = Reader(pol)
    ids = torch.tensor(list(seqs(2, (10, 10))))
    g_off, calls_off, raw_off = _capture_grads(model, reader, ids, gc=False)
    g_on, calls_on, raw_on = _capture_grads(model, reader, ids, gc=True)
    # early_stop=False: the recompute runs whole blocks, so forward hooks fire inside backward
    g_full, calls_full, raw_full = _capture_grads(model, reader, ids, gc=True, early_stop=False)
    assert raw_off == 1 and raw_on == 2 and raw_full == 2  # checkpointing recomputed block 1 in backward
    assert calls_off == calls_on == calls_full == {1: 1, 2: 1}  # ... but the capture counted it once
    assert g_off.keys() == g_on.keys() == g_full.keys() and g_off
    for n in g_off:
        torch.testing.assert_close(g_on[n], g_off[n], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(g_full[n], g_off[n], atol=1e-6, rtol=1e-5)
    assert any(g.abs().sum() > 0 for g in g_off.values())
    assert all(len(b._forward_hooks) == 0 for b in pol.layers)  # hooks removed on exit (no
    # output_hidden_states call on this model, so no transformers hooks either)


# ------------------------------------------------------------------------------------------ shared prefixes


@pytest.mark.parametrize("arch", ["llama", "qwen3.5"])
@pytest.mark.parametrize("view", ["current", "reference"])
def test_shared_prefix_equals_plain_read(pol, arch, view):
    """Two families of forks, an unrelated row, a row too short to share and different spans / layers / pools."""

    cuda = arch == "qwen3.5" and torch.cuda.is_available()  # its compiled kernels refuse CPU tensors on a GPU machine
    p = pol if arch == "llama" else Policy(make_tiny_family("qwen", pol.tokenizer).to("cuda" if cuda else "cpu"),
                                           pol.tokenizer)
    g = torch.Generator().manual_seed(3)

    def toks(n):
        return tuple(torch.randint(1000, 5000, (n,), generator=g).tolist())

    a, b = toks(90), toks(120)
    rows = [a + toks(n) for n in (12, 5, 20, 9, 7)] + [b + toks(n) for n in (30, 4)] + [toks(100), a[:70]]
    reqs = []
    for i, ids in enumerate(rows):
        s = {0: 90, 1: 90}.get(i // 5, 0) if i < 5 else 120 if i < 7 else 10
        reqs.append(ReadRequest(ids, (s, len(ids) - 1), Hidden((1, 3), "tokens" if i % 2 else "mean"), view, key=i))
    reqs.append(ReadRequest(rows[0], (95, 100), Hidden((2,), "max"), view, key="again"))
    seen = []
    h = p.model.get_input_embeddings().register_forward_hook(lambda m, i, o: seen.append(o.shape[0] * o.shape[1]))
    try:
        plain = Reader(p, batch_size=3, share_prefix=False).read(reqs)
        n_plain, seen[:] = sum(seen), []
        fast = Reader(p, batch_size=3).read(reqs)
    finally:
        h.remove()
    assert sum(seen) < 0.6 * n_plain  # the common parts ran once
    for x, y in zip(fast, plain, strict=True):
        assert_same(x, y, **({"atol": 2e-3, "rtol": 2e-3} if cuda else {}))


def test_shared_prefix_not_used_with_grad_or_in_train_mode(pol):
    a = tuple(range(1000, 1100))
    reqs = [ReadRequest(a + (i,), (99, 101), Hidden((1,), "mean"), key=i) for i in (5, 6)]
    r = Reader(pol)
    r._run_prefix = None  # calling it would raise
    r.read(reqs, grad=True)
    pol.model.train()
    try:
        r.read(reqs)
    finally:
        pol.model.eval()


@pytest.mark.parametrize("arch", ["llama", "qwen3.5"])
def test_turns_of_one_conversation_are_one_row(pol, arch):
    """Reads of prefixes of a conversation come from the full one: same values, same gradients, one row."""

    from crypsis.models.reader import LazyLogits, topk_kl

    cuda = arch == "qwen3.5" and torch.cuda.is_available()
    p = pol if arch == "llama" else Policy(make_tiny_family("qwen", pol.tokenizer).to("cuda" if cuda else "cpu"),
                                           pol.tokenizer)
    g = torch.Generator().manual_seed(5)
    ids = tuple(torch.randint(1000, 5000, (96,), generator=g).tolist())
    other = ids[:40] + tuple(torch.randint(1000, 5000, (30,), generator=g).tolist())  # shares a start, not a prefix
    reqs = []
    for v in ("current", "reference"):
        for t, e in enumerate((30, 62, 96)):
            reqs += [ReadRequest(ids[:e], (e - 12, e - 1), Hidden((1, 3), "mean"), v, key=(v, t, "h")),
                     ReadRequest(ids[:e], (e - 12, e), Logprobs(), v, key=(v, t, "lp"))]
        reqs.append(ReadRequest(other, (50, 60), Hidden((2,), "last"), v, key=(v, "other")))
        reqs.append(ReadRequest(ids[:62], (50, 60), Logits(4), v, key=(v, "top")))
    reqs.append(ReadRequest(ids[:62], (50, 60), Logits(0), key="full"))
    reqs.append(ReadRequest(ids[:62], (50, 60), Logits(0, lazy=True), key="lazy"))

    def loss(res):
        out = 0.0
        for q, r in zip(reqs, res, strict=True):
            if q.view == "current" and r.hidden is not None:
                out = out + sum(x.pow(2).sum() for x in r.hidden.values())
            elif q.view == "current" and r.logprobs is not None:
                out = out - r.logprobs.mean()
        return out

    def grads(res):
        p.model.zero_grad(set_to_none=True)
        loss(res).backward()
        got = {n: q.grad.clone() for n, q in p.model.named_parameters() if q.grad is not None}
        p.model.zero_grad(set_to_none=True)
        return got

    rows = []
    h = p.model.get_input_embeddings().register_forward_hook(lambda m, i, o: rows.append(o.shape[0]))
    r = Reader(p, lm_chunk=4)
    try:
        together = r.read(reqs, grad=True)
        assert sum(rows) == 4  # (the conversation, the other row) x two views
    finally:
        h.remove()
    alone = [r.read([q], grad=True)[0] for q in reqs]
    tol = {"atol": 2e-3, "rtol": 2e-3} if cuda else {}
    for q, x, y in zip(reqs, together, alone, strict=True):
        if q.key != "lazy":
            assert_same(x, y, **tol)
    lazy, full = together[-1].logits, together[-2].logits
    assert isinstance(lazy, LazyLogits)
    ref = (full.detach().topk(5).indices, full.detach().topk(5).values - 0.1, full.detach().topk(5).values[:, 0] - 3)
    torch.testing.assert_close(lazy.map(lambda lp, *x: topk_kl(lp, x), *ref), topk_kl(full, ref))
    a, b = grads(together), grads(alone)
    assert a.keys() == b.keys() and a
    for n in a:
        torch.testing.assert_close(a[n], b[n], atol=1e-2 if cuda else 1e-4, rtol=2e-2 if cuda else 1e-3)


def test_grad_reads_are_batched_by_tokens(pol):
    reqs = [ReadRequest(tuple(range(1000 + i, 1000 + i + n)), (1, n), Hidden((1,), "mean"), key=i)
            for i, n in enumerate((60, 50, 20, 20, 20))]
    rows = []
    h = pol.model.get_input_embeddings().register_forward_hook(lambda m, i, o: rows.append(tuple(o.shape[:2])))
    try:
        r = Reader(pol, grad_tokens=64)
        small = r.read(reqs, grad=True)
        assert rows == [(1, 60), (1, 50), (3, 20)]
        rows.clear()
        big = r.read(reqs)  # no-grad reads keep batch_size
        assert rows == [(5, 60)]
    finally:
        h.remove()
    for x, y in zip(small, big, strict=True):
        assert_same(x, y)
