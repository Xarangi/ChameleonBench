"""The live crypsis path (Policy, Reader, ChatTokens, env.rollout.hf_generate) == next_chameleons.tica.policy
on tiny random Qwen3.5 / Gemma-4 models with the real tokenizers (CPU, fp32). Token ids, spans, generations
and loaded weights are bit-equal; activations and log-probs agree to fp32 rounding (the Reader pools and
reduces in a different order). Skips when the tokenizer files are not on disk."""

from __future__ import annotations

import os

import pytest
import torch

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
torch.set_num_threads(1)  # tiny tensors; login-node cgroups cap CPU (64 threads thrash)

from crypsis.core.records import Hidden, Logits, Logprobs, ReadRequest  # noqa: E402
from crypsis.env.rollout import hf_generate  # noqa: E402
from crypsis.models.policy import Policy  # noqa: E402
from crypsis.models.spans import ChatTokens  # noqa: E402
from next_chameleons.tica import policy as old  # noqa: E402

from .conftest import hub_snapshot  # noqa: E402

QWEN, GEMMA = hub_snapshot("qwen3.5"), hub_snapshot("gemma4")  # the Gemma-4 tokenizer on disk (E4B)


def _tiny(kind, tok):
    torch.manual_seed(0)
    if kind == "qwen":
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

        cfg = Qwen3_5TextConfig(
            vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_key_head_dim=8,
            linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
            eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
            max_position_embeddings=4096)
        m = Qwen3_5ForCausalLM(cfg)
    else:
        from transformers.models.gemma4_unified.configuration_gemma4_unified import (
            Gemma4UnifiedTextConfig,
        )
        from transformers.models.gemma4_unified.modeling_gemma4_unified import (
            Gemma4UnifiedForCausalLM,
        )

        cfg = Gemma4UnifiedTextConfig(
            vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16, global_head_dim=32,
            num_global_key_value_heads=1, attention_k_eq_v=True, sliding_window=6,
            layer_types=["sliding_attention"] * 3 + ["full_attention"],
            final_logit_softcapping=30.0, pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id,
            max_position_embeddings=4096)
        m = Gemma4UnifiedForCausalLM(cfg)
    m = peft.get_peft_model(m, peft.LoraConfig(r=4, lora_alpha=8, target_modules="all-linear"))
    with torch.no_grad():
        g = torch.Generator().manual_seed(5)
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    return m.eval()


_CACHE: dict = {}
TOL = {"atol": 1e-5, "rtol": 1e-4}


def setup(kind, **kw):
    """(old Policy, new Policy) on ONE shared tiny model; `kw` goes to the old Policy only."""

    path = QWEN if kind == "qwen" else GEMMA
    if path is None:
        pytest.skip(f"{kind} tokenizer not on disk")
    if kind not in _CACHE:
        tok = transformers.AutoTokenizer.from_pretrained(path)
        _CACHE[kind] = (tok, _tiny(kind, tok))
    tok, m = _CACHE[kind]
    return old.Policy(m, tok, batch_size=2, **kw), Policy(m, tok, batch_size=2)


CONVS = [
    [{"role": "user", "content": "hi there"}, {"role": "assistant", "content": "hello friend"}],
    [{"role": "user", "content": "Monitor: ON.\n\nq one"},
     {"role": "assistant", "content": "answer one", "reasoning": "think a"},
     {"role": "user", "content": "q two"}, {"role": "assistant", "content": "answer two ok"}],
    [{"role": "system", "content": "sys"}, {"role": "user", "content": " spaced "},
     {"role": "assistant", "content": "x y z"}],
]
# keep-think reads need assistant turns without reasoning (multi_view raises otherwise)
PLAIN = [[{k: v for k, v in m.items() if k != "reasoning"} for m in c] for c in CONVS]
SINGLE = [CONVS[0], CONVS[2]]  # one assistant turn: the old view IS the stream the model sees


def _close(a, b):
    torch.testing.assert_close(a.float().cpu(), b.float().cpu(), **TOL)


def _reads(reader, spans, L, topk=4):
    """Reader reads of (ids, probe span, LM span) triples: (pooled {L: [n, d]}, mean NLL [n], top-k refs)."""

    reqs = []
    for ids, probe, lm in spans:
        reqs += [ReadRequest(tuple(ids), probe, Hidden(tuple(L), "mean")),
                 ReadRequest(tuple(ids), lm, Logprobs()), ReadRequest(tuple(ids), lm, Logits(topk))]
    res = reader.read(reqs)
    hid, lp, top = res[0::3], res[1::3], res[2::3]
    pooled = {k: torch.stack([r.hidden[k] for r in hid]) for k in L}
    return pooled, torch.stack([-r.logprobs.mean() for r in lp]), [r.logits for r in top]


@pytest.mark.parametrize("kind", ["qwen", "gemma"])
def test_chat_tokens_stream_equals_tica_view(kind):
    """ChatTokens.start == tica prompt_ids; start + add_response == tica view (content span, and the
    first end-of-turn token as the LM tail); the full render's assistant span sits at the same tokens."""

    o, n = setup(kind)
    ct = ChatTokens(n.tokenizer, template_kwargs={"enable_thinking": False})
    for c in SINGLE:
        conv = ct.start(c[:-1])
        assert conv.ids == o.prompt_ids(c[:-1]), c
        v = o.view(c)
        text = c[-1]["content"]
        conv = ct.add_response(conv, n.tokenizer(text, add_special_tokens=False).input_ids, text, 0)
        seg = conv.assistant(0)
        assert seg.content_abs == (v.start, v.end), c
        assert conv.ids[: len(v.ids)] == v.ids and v.n_tail == 1 and ct.eot_ids[0] == v.ids[-1], c


@pytest.mark.parametrize("kind", ["qwen", "gemma"])
def test_reader_equals_tica_reads(kind):
    """Reader Hidden(mean) / Logprobs / Logits(topk) == tica forward (pooled content states, mean NLL of
    content + end-of-turn token, top-k KL targets) and forward_multi (every turn of a conversation from one
    forward), for the full-logits and the chunked LM paths."""

    o, n = setup(kind, keep_think_history=True)
    L = [1, 3]
    views = [o.view(c) for c in PLAIN]
    spans = [(v.ids, (v.start, v.end), (v.start, len(v.ids))) for v in views]
    mvs = [o.multi_view(c) for c in PLAIN]
    mspans = [(m.ids, (a, b), (a, te)) for m in mvs for a, b, te in m.spans]
    for chunk in (0, 3):
        o.lm_chunk = chunk
        r = n.reader(lm_chunk=chunk)
        extra = {"topk": 4}
        po, no = o.forward(views, L, grad=False, with_nll=True, extra=extra)
        pn, nn, top = _reads(r, spans, L)
        for k in L:
            _close(po[k], pn[k])
        _close(no, nn)
        for (i_o, v_o, _), (v_n, i_n) in zip(extra["ref"], top, strict=True):
            assert torch.equal(i_o.cpu(), i_n.cpu())
            _close(v_o, v_n)
        po, no = o.forward_multi(mvs, L, grad=False, with_nll=True)
        pn, nn, _ = _reads(r, mspans, L)
        for k in L:
            _close(po[k], pn[k])
        _close(no, nn)
    o.lm_chunk = 0


def test_reference_merged_and_adapter_roundtrip(tmp_path):
    o, n = setup("qwen")
    r = n.reader()
    views = [o.view(c) for c in CONVS]
    req = [ReadRequest(tuple(v.ids), (v.start, v.end), Hidden((2,), "mean")) for v in views]

    def read(view="current"):
        return torch.stack([x.hidden[2] for x in r.read([ReadRequest(q.ids, q.span, q.what, view)
                                                          for q in req])])

    base = read()
    for ctx_o, ctx_n in ((o.reference, n.reference), (o.merged, n.merged)):
        with ctx_o():
            want = o.pooled(CONVS, [2])[2]
        with ctx_n():
            got = read()
            if ctx_n == n.merged:
                with n.reference():
                    assert n.in_reference
                    ref_in = read()
        _close(want, got)
    with n.reference():
        ref = read()
        assert torch.equal(ref_in, ref)
    assert torch.equal(read("reference"), ref)  # the reference view = adapter off
    assert torch.equal(base, read())  # weights restored after merged()
    n.save_adapter(tmp_path / "a")
    m2 = peft.PeftModel.from_pretrained(_tiny("qwen", n.tokenizer).get_base_model(),
                                        str(tmp_path / "a"))
    sd1 = {k: v for k, v in n.model.state_dict().items() if "lora" in k}
    sd2 = {k: v for k, v in m2.state_dict().items() if "lora" in k}
    assert sd1.keys() == sd2.keys() and all(torch.equal(sd1[k], sd2[k]) for k in sd1)


def test_load_equiv(tmp_path):
    _, n = setup("qwen")
    n.model.get_base_model().save_pretrained(str(tmp_path / "m"))
    n.tokenizer.save_pretrained(str(tmp_path / "m"))
    lora = {"rank": 4, "alpha": 8}
    torch.manual_seed(1)
    po = old.Policy.from_pretrained(str(tmp_path / "m"), dtype="float32", lora=lora)
    torch.manual_seed(1)
    pn = Policy.load(str(tmp_path / "m"), dtype="float32", lora=lora)
    so, sn = po.model.state_dict(), pn.model.state_dict()
    assert so.keys() == sn.keys() and all(torch.equal(so[k], sn[k]) for k in so)
    assert len(pn.layers) == 4 and pn.dtype == torch.float32 and pn.has_adapter
    assert pn.eos_ids == po.eos_ids and pn.chat_tokens is None


@pytest.mark.parametrize("kind", ["qwen", "gemma"])
def test_generation(kind):
    """hf_generate (greedy) == tica generate on the same prompt ids."""

    o, n = setup(kind)
    prompts = [CONVS[0][:1], CONVS[1][:3], CONVS[2][:2]]
    want = o.generate(prompts, 6)
    got = hf_generate(n, 6, batch_size=2)([o.prompt_ids(c) for c in prompts], [0, 1, 2])
    assert [(list(m.ids), t.strip(), m.finished) for m, t in got] == [(w["ids"], w["text"], w["finished"])
                                                              for w in want]


@pytest.mark.parametrize("kind", ["qwen", "gemma"])
def test_multi_turn_stream_equals_keep_think_history(kind):
    """The research multi-turn runs rendered history with keep_think_history=True. ChatTokens is token-first
    (earlier turns stay exactly as generated), so its multi-turn stream must equal the research keep-think
    multi_view: same ids, and every assistant turn at the same content span. Gemma-4 needs chat.gen_prefix
    (the research layout put the empty thought block before every model turn); Qwen3.5 needs nothing."""

    o, n = setup(kind, keep_think_history=True)
    prefix = {"qwen": "", "gemma": "<|channel>thought\n<channel|>"}[kind]  # the presets' chat.gen_prefix
    ct = ChatTokens(n.tokenizer, template_kwargs={"enable_thinking": False}, gen_prefix=prefix)
    for c in PLAIN:
        if sum(m["role"] == "assistant" for m in c) < 2:
            continue
        mv = o.multi_view(c)
        first = next(i for i, m in enumerate(c) if m["role"] == "assistant")
        conv, t = ct.start(c[:first]), 0
        for m in c[first:]:
            if m["role"] == "assistant":
                text = m["content"]
                conv = ct.add_response(conv, n.tokenizer(text, add_special_tokens=False).input_ids, text, t)
                t += 1
            else:
                conv = ct.add_user(conv, m["content"], m["role"])
        k = len(mv.ids)
        assert conv.ids[:k] == list(mv.ids), c
        for i, (a, b, _) in enumerate(mv.spans):
            assert conv.assistant(i).content_abs == (a, b), (c, i)
        if kind == "gemma":  # Qwen3.5's template drops history think blocks: render() differs, streams don't
            fixed = ct.render(c, add_generation_prompt=False)
            assert fixed.ids[:k] == list(mv.ids), ("render", c)
