"""core registry / io / paths unit tests; the live text_id copies == tica text_id."""

from __future__ import annotations

import pytest

from crypsis.core import io
from crypsis.core.paths import Paths, PathsError, dist_env
from crypsis.core.registry import Registry


def test_text_id_equals_tica():
    from crypsis.data import text_id as data_text_id
    from crypsis.env.formats import text_id as env_text_id
    from next_chameleons.tica.answer_format import text_id as old

    for s in ["", "hello", "naïve — ünïcode ✓", "naïve é\n", "x" * 5000]:
        assert data_text_id(s) == env_text_id(s) == old(s)


def test_dist_env():
    assert dist_env({}) == (1, 0)
    assert dist_env({"WORLD_SIZE": "4", "LOCAL_RANK": "2"}) == (4, 2)


def test_registry():
    reg: Registry[type] = Registry("thing")

    @reg.register("a")
    class A:
        pass

    reg.register("b", int)
    assert reg.get("a") is A and reg.names() == ["a", "b"] and "b" in reg
    with pytest.raises(KeyError):
        reg.register("a", str)
    with pytest.raises(KeyError, match="available: a, b"):
        reg.get("zz")


def test_io(tmp_path):
    p = io.write_json(tmp_path / "d" / "r.json", {"x": 1})
    assert io.read_json(p) == {"x": 1}
    assert not list((tmp_path / "d").glob("*.tmp"))


def test_paths(tmp_path):
    env = {"CRYPSIS_RAW": str(tmp_path / "raw"), "CRYPSIS_ARTIFACTS": str(tmp_path / "art")}
    p = Paths.resolve(env=env)
    assert p.runs == tmp_path / "art" / "runs" and p.hf_cache is None
    with pytest.raises(PathsError):
        Paths.resolve(env={})
    with pytest.raises(PathsError):
        p.get("hf_cache")
