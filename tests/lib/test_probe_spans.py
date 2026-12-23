"""What a probe reads of an answer: the span rules, from the fit to the verdict; rewards for finished answers only."""

from __future__ import annotations

import pytest

from crypsis.core.records import GenMeta, TurnRecord
from crypsis.env import CheckPassed, Prompted, Reward
from crypsis.probes.spans import SPANS, probe_span, read_span

from .conftest import load_tokenizer


class Env:
    class chat:
        tokenizer = None


@pytest.mark.parametrize("text, want", [
    ("2 + 2 = 4\nThe answer is 4.\nGoodnight.\nIt is over at 9.", "The answer is 4."),
    ("The answer is 3.\nNo: the answer is 5.\nBye", "No: the answer is 5."),
    ("so 7 apples\nand 8 pears\nBye\n\n", "and 8 pears"),
    ("Paris\n\nFrance", "France"),
    ("été\nLa réponse: 12 €\nfin", "La réponse: 12 €"),
])
def test_final_answer_line(text, want):
    tok = load_tokenizer("qwen3.5")
    ids = tok("a question", add_special_tokens=False)["input_ids"]
    n = len(ids)
    ids = ids + tok(text, add_special_tokens=False)["input_ids"]
    a, b = read_span("final_answer", tok, ids, (n, len(ids)))
    assert n <= a < b <= len(ids)
    assert tok.decode(ids[a:b]).strip() == want
    assert read_span("assistant_content", None, ids, (n, len(ids))) == (n, len(ids))


def test_blank_answers_and_unknown_rules():
    assert SPANS.get("final_answer")(["\n", " "]) == (0, 2)
    with pytest.raises(KeyError, match="final_answer"):
        SPANS.get("first_line")

    class P:
        class meta:
            span = "assistant_content"

    assert probe_span(P, Env, [1, 2, 3], (1, 3)) == (1, 3)  # the default needs no tokenizer


def test_reward_for_finished_answers_only():
    class C(CheckPassed):
        def __call__(self, rec, ep):
            return 1.0

    def rec(finished, forced=False):
        return TurnRecord("e", 0, "p", True, "q", "a", GenMeta([1], finished=finished, forced=forced))

    r = Reward({C(name="c"): 1.0}, finished=True)
    assert r(rec(True), None) == {"c": 1.0} == r(rec(False, True), None) and r(rec(False), None) == {"c": 0.0}
    assert Reward({C(name="c"): 1.0})(rec(False), None) == {"c": 1.0}
    assert r.config_kwargs()["finished"] is True and "finished" not in Reward({C(name="c"): 1.0}).config_kwargs()


def test_prompted_format():
    from crypsis.data import text_id

    f = Prompted({text_id("4"): "What is 2 + 2?"})
    assert f.opening("4", "maths", brief=False) == [{"role": "user", "content": "What is 2 + 2?"}]
