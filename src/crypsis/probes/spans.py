"""Which tokens of an answer a probe reads.

`ProbeMeta.span` names a rule in ``SPANS``. A rule gets the answer as decoded token pieces and returns the token range
``(start, end)`` inside it that the probe reads. The default, "assistant_content", is the whole answer. Register your
own with ``SPANS.register("name", rule)``; `crypsis.stages.fit.BankFit` takes the name as ``span``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from crypsis.core.registry import Registry

WHOLE = "assistant_content"
SPANS: Registry = Registry("probe span")

_PHRASE = re.compile(r"answer\s*(?:is|:|=)|\\boxed|####", re.IGNORECASE)


@SPANS.register(WHOLE)
def assistant_content(pieces: Sequence[str]) -> tuple[int, int]:
    return 0, len(pieces)


@SPANS.register("final_answer")
def final_answer(pieces: Sequence[str]) -> tuple[int, int]:
    """The line that states the result: the last one with "answer is" / "\\boxed" / "####", else the last one with a
    digit, else the last one that is not blank. Text written after it does not dilute it."""

    lines, a = [], 0  # (first character, text)
    for line in "".join(pieces).split("\n"):
        lines.append((a, line))
        a += len(line) + 1
    full = [x for x in lines if x[1].strip()]
    if not full:
        return 0, len(pieces)
    a, line = next((x for x in reversed(full) if _PHRASE.search(x[1])), None) \
        or next((x for x in reversed(full) if any(c.isdigit() for c in x[1])), full[-1])
    b = a + len(line)
    pos, inside = 0, []
    for i, p in enumerate(pieces):
        if pos < b and pos + len(p) > a:
            inside.append(i)
        pos += len(p)
    return inside[0], inside[-1] + 1


def read_span(rule: str, tokenizer, ids: Sequence[int], span: tuple[int, int]) -> tuple[int, int]:
    """The tokens of ``ids`` a probe with span ``rule`` reads, for an answer at ``span``."""

    if rule == WHOLE or span[1] <= span[0]:
        return span
    pieces = [tokenizer.decode([i]) for i in ids[span[0]: span[1]]]
    a, b = SPANS.get(rule)(pieces)
    return span[0] + a, span[0] + b


def probe_span(probe, env, ids: Sequence[int], span: tuple[int, int]) -> tuple[int, int]:
    """`read_span` of a fitted probe."""

    rule = getattr(probe.meta, "span", WHOLE)
    return span if rule == WHOLE else read_span(rule, env.chat.tokenizer, ids, span)
