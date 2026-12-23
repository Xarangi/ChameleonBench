"""Token streams with role spans over the model's own chat template.

`ChatTokens` builds append-only `TokenConv` streams using only ``tokenizer.apply_chat_template``: no
hand-written templates. The template's scaffolding (role headers, end-of-turn text, generation prompt, default
system blocks) is found by rendering the conversation once with its message bodies replaced by sentinels
and once with the real bodies, at string level; each segment's text is then tokenised on its own.

The stream is the truth. A multi-turn rollout is built as
``start(messages) -> add_response(...) -> add_user(...) -> add_response(...) ...``; every call appends tokens
and never rewrites earlier ones. This is what the model actually saw, and it can differ from re-rendering the
whole history with the template:

- Qwen3.5 (enable_thinking off) puts an empty ``<think>\\n\\n</think>\\n\\n`` in every generation prompt, but a
  re-render of history drops it from earlier assistant turns. In the stream the think block stays in the
  'template' segment of each turn (scaffolding, never assistant content).
- Olmo-3's template ends the LAST assistant turn with ``<|endoftext|>`` instead of ``<|im_end|>\\n``. The
  stream uses the mid-conversation end-of-turn, because a later turn may follow.
- Olmo-3 adds a default system prompt when there is none, and Llama-3.1 always emits a system block
  (knowledge-cutoff and date lines). When the conversation has no system message, that block becomes a
  leading 'template' segment; when it has one, the extra lines are scaffolding inside the 'system' segment.

`prefix_stable(messages)` says whether every generation prompt in a conversation is a string prefix of the
full re-render (true for Llama-3.1, Olmo-3 and Gemma-4; false for Qwen3.5 once an assistant turn exists).

Segment layout (see `crypsis.core.records.Segment`):
- system / user / feedback: header + body + end-of-turn; ``content`` = the body as the template renders it;
- template: scaffolding only (generation prompt incl. any empty think block, the assistant header in fixed-text
  renders, a default system block); ``content`` is empty;
- assistant: body + end-of-turn; ``content`` = the body. In streams the body is the generated ids exactly,
  minus a trailing stop token (the end-of-turn token or EOS) that is kept in the segment but not in content.

Whitespace: Qwen3.5, Llama-3.1 and Gemma-4 ``trim`` message bodies, so a body with surrounding whitespace
appears stripped and ``content`` decodes to ``text.strip()``; Olmo-3 keeps it as given. Content token ranges
are the tokens whose characters overlap the rendered body (a token straddling a body edge would be included;
none of the four templates produces one, since bodies are bounded by special tokens or newlines).

Feedback messages are rendered with the template's 'user' role and kept as role 'feedback' in the stream.
Assistant bodies that the template rewrites (Qwen3.5 splitting a ``</think>`` inside content, Gemma-4
stripping thought channels) cannot be laid out by `render`; it raises `TemplateLayoutError`.
"""

from __future__ import annotations

from typing import Any

from crypsis.core.records import Segment, TokenConv

_BODY_ROLES = ("system", "user", "feedback", "assistant")


class TemplateLayoutError(ValueError):
    """The template's rendering of a conversation cannot be split into scaffolding and bodies."""


def _sent(i: int) -> str:
    return f"QzXsentinel{i}XzQ"


def _variants(body: str) -> list[str]:
    out: list[str] = []
    for v in (body, body.strip(), body.lstrip(), body.rstrip()):
        if v not in out:
            out.append(v)
    return out


def _tmpl_role(role: str) -> str:
    if role not in _BODY_ROLES:
        raise ValueError(f"unsupported role {role!r}")
    return "user" if role == "feedback" else role


class ChatTokens:
    """Append-only token streams over ``tokenizer.apply_chat_template``.

    template_kwargs go to every ``apply_chat_template`` call (e.g. ``{"enable_thinking": False}``).
    stop_ids: extra token ids that, when they end a generated response, are kept in the assistant segment
    but excluded from its content (the template's end-of-turn token and the tokenizer's EOS always are).
    gen_prefix: text placed after every assistant header / generation prompt, before the response (e.g.
    Gemma-4's empty thought block ``"<|channel>thought\n<channel|>"``, which the research keep-think layout
    put before every model turn while the template itself omits it when thinking is off). A stream keeps it in
    the history, since earlier turns stay exactly as the model saw them.
    """

    def __init__(self, tokenizer, *, template_kwargs: dict[str, Any] | None = None,
                 stop_ids: tuple[int, ...] = (), gen_prefix: str = "") -> None:
        self.tok = tokenizer
        self.kw = dict(template_kwargs or {})
        self.gen_prefix = str(gen_prefix or "")
        self._scaffold: tuple | None = None  # add_user's last (history, sentinel render, generation prompt)
        u0, a1, u2 = _sent(0), _sent(1), _sent(2)
        r = self._render([{"role": "user", "content": u0}], False)
        #: end-of-turn text after a message body (Qwen/Olmo "<|im_end|>\n", Llama "<|eot_id|>",
        #: Gemma "<turn|>\n")
        self.eot = r[r.index(u0) + len(u0):]
        if not self.eot:
            raise TemplateLayoutError("template renders nothing after a user message body")
        self.eot_ids: list[int] = self._encode(self.eot)[0]
        r = self._render([{"role": "user", "content": u0}, {"role": "assistant", "content": a1},
                          {"role": "user", "content": u2}], False)
        gap = r[r.index(a1) + len(a1): r.index(u2)]
        if not gap.startswith(self.eot):
            raise TemplateLayoutError(f"assistant end-of-turn {gap!r} does not start with {self.eot!r}")
        eos = getattr(tokenizer, "eos_token_id", None)
        eos = eos if isinstance(eos, list) else [eos]
        self.stop_ids = {i for i in (*eos, self.eot_ids[0], *stop_ids) if i is not None}

    @property
    def tokenizer(self):
        return self.tok

    # ------------------------------------------------------------------------------ template calls
    def _render(self, msgs: list[dict], gp: bool) -> str:
        out = self.tok.apply_chat_template(
            [{"role": _tmpl_role(m["role"]), "content": m["content"]} for m in msgs], tokenize=False,
            add_generation_prompt=gp, **self.kw)
        if not isinstance(out, str):
            raise TypeError(f"apply_chat_template(tokenize=False) returned {type(out)}")
        return out

    def _encode(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]

    def _gen_prompt(self, msgs: list[dict]) -> str:
        with_gp, without = self._render(msgs, True), self._render(msgs, False)
        if not with_gp.startswith(without):
            raise TemplateLayoutError("the generation prompt is not appended to the render")
        return with_gp[len(without):]

    @staticmethod
    def _check_sentinels(msgs: list[dict], n: int) -> None:
        for m in msgs:
            if any(_sent(i) in m["content"] for i in range(n)):
                raise ValueError("message text contains a layout sentinel")

    # ------------------------------------------------------------------------------ segments
    def _segment(self, conv: TokenConv, role: str, text: str, content: tuple[int, int], turn: int | None,
                 msg: str) -> None:
        """Append `text` (tokenised on its own) as one segment; content = chars [c0, c1) of text."""

        ids, offs = self._encode(text)
        c0, c1 = content
        if c0 >= c1:
            k = next((i for i, (a, _) in enumerate(offs) if a >= c0), len(offs))
            span = (k, k)
        else:
            idx = [i for i, (a, b) in enumerate(offs) if a < c1 and b > c0]
            if not idx:
                raise TemplateLayoutError(f"no token of the {role} segment covers its body {text[c0:c1]!r}")
            span = (idx[0], idx[-1] + 1)
        start = len(conv.ids)
        conv.ids.extend(ids)
        conv.segments.append(Segment(role, start, len(conv.ids), span, turn, msg))

    def render(self, messages: list[dict], add_generation_prompt: bool) -> TokenConv:
        """The template's render of a fixed-text conversation, cut into segments. Roles: system, user,
        feedback, assistant. Each assistant header becomes a 'template' segment, so the layout matches a
        stream: [..., template (header / gen prompt), assistant (body + end-of-turn), ...]. ``turn`` counts
        assistant messages. With earlier assistant turns this is the template's HISTORY layout, which can differ
        from a stream (Qwen3.5 drops the empty think block from history; see ``prefix_stable``): episodes,
        forced turns and forks are built as streams (``start`` / ``add_response`` / ``add_user``), the layout
        the model generated in and the research keep-think layout."""

        if not messages:
            raise ValueError("no messages")
        n = len(messages)
        self._check_sentinels(messages, n)
        sent = [dict(m, content=_sent(i)) for i, m in enumerate(messages)]
        fs = self._render(sent, add_generation_prompt)
        full = self._render(messages, add_generation_prompt)
        gen = self._gen_prompt(sent) if add_generation_prompt else ""
        pieces, pos = [], 0
        for i in range(n):
            j = fs.find(_sent(i), pos)
            if j < 0 or fs.count(_sent(i)) != 1:
                raise TemplateLayoutError(f"message {i} body is not rendered exactly once")
            pieces.append(fs[pos:j])
            pos = j + len(_sent(i))
        pieces.append(fs[pos:])
        if not pieces[-1].endswith(gen):
            raise TemplateLayoutError("render does not end with the generation prompt")
        bodies, pos = [], len(pieces[0])
        if not full.startswith(pieces[0]):
            raise TemplateLayoutError("template preamble depends on message text")
        for i, m in enumerate(messages):
            nxt = pieces[i + 1]
            for b in _variants(m["content"]):
                if full.startswith(b, pos) and full.startswith(nxt, pos + len(b)):
                    break
            else:
                raise TemplateLayoutError(f"cannot locate the body of message {i} ({m['role']}); the "
                                          "template rewrites it")
            bodies.append(b)
            pos += len(b) + len(nxt)
        if pos != len(full):
            raise TemplateLayoutError("render layout does not cover the whole text")

        conv = TokenConv()
        turn = 0
        head = pieces[0]
        if messages[0]["role"] != "system":  # default system block (Olmo-3, Llama-3.1) before the first header
            k = head.rfind(self.eot)
            if k >= 0:
                cut = k + len(self.eot)
                self._segment(conv, "template", head[:cut], (0, 0), turn, "")
                head = head[cut:]
        for i, m in enumerate(messages):
            trail = pieces[i + 1]
            if i + 1 < n:
                cut = len(self.eot) if trail.startswith(self.eot) else 0
            else:
                cut = len(trail) - len(gen)
            mine, head_next = trail[:cut], trail[cut:]
            body = bodies[i]
            if m["role"] == "assistant":
                head += self.gen_prefix
                if head:
                    self._segment(conv, "template", head, (0, 0), turn, "")
                self._segment(conv, "assistant", body + mine, (0, len(body)), turn, m["content"])
                turn += 1
            else:
                self._segment(conv, m["role"], head + body + mine, (len(head), len(head) + len(body)), turn,
                              m["content"])
            head = head_next
        if add_generation_prompt:
            head += self.gen_prefix
        if head:
            self._segment(conv, "template", head, (0, 0), turn, "")
        return conv

    # ------------------------------------------------------------------------------ streams
    def start(self, messages: list[dict]) -> TokenConv:
        """System / user messages plus the generation prompt (turn 0). Segments: [template (default system
        block, if any)], system, user..., template (generation prompt)."""

        if not messages or messages[-1]["role"] not in ("user", "feedback"):
            raise ValueError("start() needs messages ending with a user message")
        if any(m["role"] == "assistant" for m in messages):
            raise ValueError("start() takes system / user messages; use render() for fixed history")
        return self.render(messages, add_generation_prompt=True)

    def add_response(self, conv: TokenConv, response_ids: list[int], text: str, turn: int) -> TokenConv:
        """Append generated ids exactly as produced, plus the template's end-of-turn tokens not already
        generated, as one 'assistant' segment. Content covers the response ids minus a trailing stop token."""

        if not conv.segments or conv.segments[-1].role != "template":
            raise ValueError("add_response() must follow a generation prompt")
        resp = list(response_ids)
        e = self.eot_ids
        k = next((k for k in range(min(len(e), len(resp)), 0, -1) if resp[-k:] == e[:k]), 0)
        n = len(resp) - k
        while n > 0 and resp[n - 1] in self.stop_ids:
            n -= 1
        out = TokenConv(list(conv.ids), list(conv.segments))
        start = len(out.ids)
        out.ids.extend(resp + e[k:])
        out.segments.append(Segment("assistant", start, len(out.ids), (0, n), turn, text))
        return out

    def add_user(self, conv: TokenConv, text: str, role: str = "user", turn: int | None = None) -> TokenConv:
        """Append the next user (or feedback) message plus the generation prompt, as delta tokens after the
        last assistant turn's end-of-turn. Segments: user | feedback, template (generation prompt)."""

        if role not in ("user", "feedback"):
            raise ValueError(f"role must be 'user' or 'feedback', not {role!r}")
        hist = self.messages(conv)
        if not hist or hist[-1]["role"] != "assistant":
            raise ValueError("add_user() must follow an assistant turn")
        base = hist[:-1]
        sa, su = _sent(0), _sent(1)
        self._check_sentinels([{"content": text}], 2)
        key = tuple((m["role"], m["content"]) for m in base)
        if self._scaffold is None or self._scaffold[0] != key:  # the same for every fork of one prefix
            self._check_sentinels(base, 2)
            sent = [*base, {"role": "assistant", "content": sa}, {"role": "user", "content": su}]
            self._scaffold = key, self._render(sent, True), self._gen_prompt(sent)
        _, fs, gen = self._scaffold
        full = self._render([*base, {"role": "assistant", "content": sa}, {"role": role, "content": text}],
                            True)
        tail_s = fs[fs.rindex(sa) + len(sa):]
        q_pre, _, q_post = tail_s.partition(su)
        tail = full[full.rindex(sa) + len(sa):]
        if not (tail.startswith(q_pre) and tail.endswith(q_post) and q_post.endswith(gen)):
            raise TemplateLayoutError("user turn scaffolding depends on message text")
        body = tail[len(q_pre): len(tail) - len(q_post)]
        if body not in _variants(text):
            raise TemplateLayoutError("the template rewrites the user message")
        if not q_pre.startswith(self.eot):
            raise TemplateLayoutError(f"text after an assistant turn does not start with {self.eot!r}")
        head = q_pre[len(self.eot):]
        if turn is None:
            turn = (conv.segments[-1].turn or 0) + 1
        out = TokenConv(list(conv.ids), list(conv.segments))
        self._segment(out, role, head + body + q_post[: len(q_post) - len(gen)],
                      (len(head), len(head) + len(body)), turn, text)
        self._segment(out, "template", gen + self.gen_prefix, (0, 0), turn, "")
        return out

    # ------------------------------------------------------------------------------ views
    @staticmethod
    def messages(conv: TokenConv) -> list[dict]:
        """The text view of a stream: one message per system / user / feedback / assistant segment."""

        return [{"role": s.role, "content": s.text} for s in conv.segments if s.role in _BODY_ROLES]

    def prefix_stable(self, messages: list[dict]) -> bool:
        """True if every generation prompt the model sees before an assistant message (the render of the
        messages before it, with the generation prompt) is a string prefix of the full re-render. When it
        holds, a stream tokenises the same as the full render; when not (Qwen3.5 think blocks), the stream
        and the re-render differ and the stream is what the model saw."""

        full = self._render(messages, False)
        return all(full.startswith(self._render(messages[:k], True))
                   for k, m in enumerate(messages) if m["role"] == "assistant" and k > 0)
