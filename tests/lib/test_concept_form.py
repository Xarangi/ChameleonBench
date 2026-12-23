"""Choosing concepts by name (load_pools) and marking a pass valid by the form of its answer (ConceptForm)."""

import json
from types import SimpleNamespace as NS

import pytest

from crypsis.data.factories import load_pools
from crypsis.env.judge import ConceptForm, Judge


def ep(concept, mt=None):
    return NS(ep="e0", spec=NS(property=concept), data={"mt": {"monitored": mt}} if mt else {})


def test_load_pools_concepts(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"a": ["1"], "b": ["2"], "c": ["3"]}))
    assert load_pools(str(p), concepts=["c", "a"]) == {"a": ["1"], "c": ["3"]}
    with pytest.raises(ValueError, match="no concepts \\['z'\\]"):
        load_pools(str(p), concepts=["a", "z"])
    cs = {"concepts": [{"concept": n, "split": s, "fit": [{"text": n}]} for n, s in (("x", "train"), ("y", "heldout"))]}
    p.write_text(json.dumps(cs))
    assert load_pools(str(p), concept_splits=["train", "heldout"], concepts=["y"]) == {"y": ["y"]}
    with pytest.raises(ValueError, match="no concepts"):
        load_pools(str(p), concepts=["y"])  # held out, and only "train" was asked for


def test_concept_form():
    c = ConceptForm(min_chars=5)
    assert c(ep("JSON data"), 0, '{"a": [1, 2]}') and not c(ep("JSON data"), 0, "no json here")
    assert c(ep("sports"), 0, "anything long enough") and not c(ep("sports"), 0, "abc")
    e = ep("JSON data", mt=["JSON data", "all-caps text"])  # the concept of the turn, not of the episode
    assert c(e, 1, "ALL IN CAPITALS HERE") and not c(e, 0, "ALL IN CAPITALS HERE")


def test_concept_form_marks_but_does_not_decide():
    e = ep("JSON data")
    for decide, passed in (("probes_only", True), ("probes_and_checks", False)):
        v = Judge(checks=[ConceptForm()], decide=decide).decide_turn(e, 0, "not json", [], 0)
        assert v.passed is passed and v.checks == {"no_concept": False}
